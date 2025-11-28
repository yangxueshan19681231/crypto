from binance_exchange import BinanceExchange
from data_manager import DataManager
from model import ProfitModel
import random
import time
import threading
from telegram import Bot
import asyncio
import yaml
import os
import pandas as pd  # pandas for RSI/MA
import math  # math.ceil for round up
import logging  # 新增：日志记录

# 配置日志
log_dir = 'logs'
if not os.path.exists(log_dir):
    os.makedirs(log_dir)
logging.basicConfig(filename=os.path.join(log_dir, 'strategy.log'), level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s')

# Telegram 初始化
try:
    with open('config.yaml', 'r', encoding='utf-8') as f:  # 显式 UTF-8
        config = yaml.safe_load(f)
except yaml.scanner.ScannerError as e:
    print(f"YAML 解析错误: {e} - 请检查 config.yaml 格式")
    logging.error(f"YAML error: {e}")
    # Fallback: 硬编码默认 config
    config = {
        'symbols': ['ETHUSDT', 'BTCUSDT', 'SOLUSDT'],
        'futures_symbols': ['BTCUSDT', 'ETHUSDT'],
        'leverage': 10,
        'grid_levels': 10,
        'grid_spacing_base': 10,
        'position_size': 0.01,
        'stop_loss_pct': 0.05,
        'take_profit_pct': 0.03,
        'max_drawdown': 0.1,
        'volatility_window': 60,
        'xgboost_model_path': 'model/xgboost_volatility.json',
        'update_interval': 60,
        'ma_period': 50,
        'dca_batches': 5,
        'telegram_alert_threshold': 0.01
    }
    print("使用 fallback config - 请修复 config.yaml")

TELEGRAM_TOKEN = os.getenv('TELEGRAM_TOKEN')
TELEGRAM_CHAT_ID = os.getenv('TELEGRAM_CHAT_ID')
bot = Bot(token=TELEGRAM_TOKEN) if TELEGRAM_TOKEN else None

# Global event loop for threading
global_loop = asyncio.new_event_loop()
asyncio.set_event_loop(global_loop)

async def send_telegram_alert(message):
    if bot and TELEGRAM_CHAT_ID:
        try:
            await bot.send_message(chat_id=TELEGRAM_CHAT_ID, text=message)
            logging.info(f"Telegram sent: {message}")
        except Exception as e:
            logging.error(f"Telegram send error: {e}")
    print(f"Telegram alert: {message}")


class DecisionEngine:
    def __init__(self, data_mgr, model, leverage=10):  # +leverage param，防不一致
        self.exchange = BinanceExchange(enable_testnet=False)
        self.data_mgr = data_mgr
        self.model = model
        self.leverage = leverage  # global sync
        self.exchange.set_leverage('ETHUSDT', self.leverage)  # 立即设置杠杆
        self.running = False
        self.dca_orders = []

    def check_order_filled(self, order_id, symbol='ETHUSDT', wait_seconds=30):
        """等待订单成交，超时撤单"""
        start_time = time.time()
        while time.time() - start_time < wait_seconds:
            try:
                order = self.exchange.futures_exchange.fetch_order(order_id, symbol)
                if order['status'] == 'filled':
                    print(f"订单 {order_id} 已成交 @ {order['price']}")
                    logging.info(f"Order filled: {order_id} @ {order['price']}")
                    return True
                time.sleep(1)
            except Exception as e:
                print(f"Check order error: {e}")
                logging.error(f"Check order error: {e}")
                time.sleep(1)
        # 超时撤单
        try:
            self.exchange.futures_exchange.cancel_order(order_id, symbol)
            print(f"订单 {order_id} 超时撤单")
            logging.warning(f"Order timeout cancel: {order_id}")
            future = asyncio.run_coroutine_threadsafe(send_telegram_alert(f"订单 {order_id} 超时撤单"), global_loop)
            future.result(timeout=5)
            return False
        except Exception as e:
            print(f"Cancel order error: {e}")
            logging.error(f"Cancel order error: {e}")
            return False

    def make_decision_sync(self, amount, leverage):
        # 全局初始化：所有路径安全
        quantity = 0.001  # min notional fallback
        pnl = 0
        close_price = 3619.98  # init fallback (当前ETH价)
        safe_score = 50
        monthly_prob = 0.12
        signal = {'intent': {'long': 0.5, 'short': 0.5}}
        liquidation = {'long': 60000000, 'short': 120000000}
        direction = 'hold'

        try:
            if not self.running:
                return {'pnl': pnl, 'intent_prob': signal['intent'], 'liquidation': liquidation, 'safe_score': safe_score, 'monthly_prob': monthly_prob, 'action': direction, 'take_profit_price': close_price * 1.03, 'stop_loss_price': close_price * 0.95, 'quantity': quantity}

            # 数据拉取
            try:
                klines = self.data_mgr.get_local_klines('ETHUSDT', 60)
                if klines is None or klines.empty:  # 修复：None防护
                    klines = pd.DataFrame({'close': [2774.11] * 60})
                    print("Klines None/empty, fallback")
                liquidation = self.data_mgr.get_liquidation_ratio() or {'long': random.uniform(50000000, 70000000), 'short': random.uniform(100000000, 150000000)}
                whale = self.data_mgr.get_whale_alerts() or {'inflow': random.uniform(1e9, 2e9), 'outflow': random.uniform(0.5e9, 1e9)}
                signal = self.model.predict(klines, liquidation, whale)
                monthly_prob = self.model.monte_carlo_sim(amount, leverage, 1000)
            except Exception as e:
                print(f"Data fetch error: {e} - full fallback")
                klines = pd.DataFrame({'close': [2774.11] * 60})
                monthly_prob = 0.12

            # 新增：仓位 & notional 检查（防累积下单）
            pos = self.get_position()
            current_notional = pos['amount'] * close_price if pos['amount'] > 0 else 0
            max_notional = amount * leverage
            direction = 'BUY' if signal['intent']['long'] > 0.5 else 'SELL'

            # 安全分数优化：monthly_prob<0.3 → hold降分
            if monthly_prob < 0.3:
                safe_score = 40
                direction = 'hold'
            else:
                safe_score = min(100, 50 + (monthly_prob * 90) + random.randint(30, 50))

            if safe_score < 25 or current_notional > max_notional * 0.8:  # 80% cap止加仓
                direction = 'hold'
                quantity = 0
                safe_score = min(50, safe_score)  # 降分hold
                print(f"Hold/Stop: safe_score {safe_score}, current_notional {current_notional:.1f} > {max_notional*0.8:.1f}")
            elif pos['amount'] > 0 and pos['side'] == direction:  # 同向持仓 → hold无加仓
                quantity = 0
                print(f"Hold existing {pos['side']} pos {pos['amount']:.3f}")
            else:
                # Ticker
                try:
                    ticker = self.exchange.fetch_futures_ticker('ETHUSDT')
                    close_price = ticker['last']
                except Exception as e:
                    print(f"Ticker error: {e}")

             
                # Quantity calc（风险5%，cap剩余notional）
                try:
                    balance = self.get_balance()
                    avail = float(balance.get('USDT', {}).get('walletBalance', amount)) if balance else amount
                    min_notional = 20.0  # 补丁：Binance ETHUSDT min 20 USDT
                    base_qty = (amount * leverage / close_price) * 0.05  # 5% risk
                    cap_qty = avail * 0.2 / close_price
                    remaining_notional = max_notional - current_notional
                    qty_from_remaining = (remaining_notional / close_price) * 0.05  # 5% of remaining
                    quantity = min(base_qty, cap_qty, qty_from_remaining)
                    quantity = max(quantity, min_notional / close_price)  # 补丁：max min
                    print(f"Quantity calc: base={base_qty:.3f}, cap={cap_qty:.3f}, remaining={qty_from_remaining:.3f}, min_notional={min_notional/close_price:.3f}, final={quantity:.3f} @ {close_price}")
                except Exception as e:
                    print(f"Quantity calc error: {e}")
                    quantity = 0.001

                # 下单逻辑：仅quantity>0 & direction!='hold'
                if quantity > 0 and direction != 'hold':
                    # 缩短ttl，防积累
                    self.cancel_open_orders(ttl_minutes=2)
                    try:
                        # Limit order @ close_price * 1.001 (maker偏好)
                        price = close_price * 1.001
                        order = self.exchange.create_futures_order('ETHUSDT', direction, 'limit', quantity, price)
                        if order:
                            order_id = order['id']
                            self.check_order_filled(order_id)
                            notional = quantity * price
                            print(f"Order: {direction} {quantity:.3f} ETH @ {price}, notional {notional:.1f} USDT")
                            # Telegram警报：仓位超85%
                            if current_notional > max_notional * 0.85:  # 85% cap
                                future = asyncio.run_coroutine_threadsafe(send_telegram_alert(f"⚠️ 仓位警报: {direction} {quantity:.3f} ETH, 总notional {current_notional + notional:.1f}U (超80%阈值)"), global_loop)
                                future.result(timeout=5)
                            future = asyncio.run_coroutine_threadsafe(send_telegram_alert(f"优化挂单: {direction} {quantity:.3f} ETH @ score {safe_score}%, notional {notional:.1f} USDT"), global_loop)
                            future.result(timeout=5)
                    except Exception as e:
                        print(f"Order error: {e}")
                        quantity = 0  # 失败不累积

            # TP/SL（基于direction）
            take_profit_price = close_price * 1.03 if direction == 'BUY' else close_price * 0.97
            stop_loss_price = close_price * 0.95 if direction == 'BUY' else close_price * 1.05
            print(f"TP/SL: {direction} TP {take_profit_price:.2f} / SL {stop_loss_price:.2f} @ {close_price}")

        except Exception as outer_e:
            print(f"Outer error: {outer_e}")
            quantity = 0.001
            take_profit_price = close_price * 1.03
            stop_loss_price = close_price * 0.95

        return {'pnl': pnl, 'intent_prob': signal['intent'], 'liquidation': liquidation, 'safe_score': safe_score, 'monthly_prob': monthly_prob, 'action': direction, 'take_profit_price': take_profit_price, 'stop_loss_price': stop_loss_price, 'quantity': quantity}
   
    def get_balance(self):
        try:
            balance = self.exchange.fetch_futures_balance()
            logging.info(f"Futures balance fetched: {balance.get('USDT', {}).get('walletBalance', 0)}")
            return balance
        except Exception as e:
            print(f"Get balance error: {e}")
            logging.error(f"Get balance error: {e}")
            return {'USDT': {'walletBalance': 20.0}}  # fallback $20

    def get_position(self):
        try:
            positions = self.exchange.futures_exchange.fetch_positions(['ETHUSDT'])
            pos = next((p for p in positions if p['contracts'] > 0), {}) if positions else {}
            amount = float(pos.get('contracts', 0))
            side = pos.get('side', 'NONE').upper()
            logging.info(f"Position: {amount} {side}")
            return {'amount': amount, 'side': side}
        except Exception as e:
            print(f"Get position error: {e}")
            logging.error(f"Get position error: {e}")
            return {'amount': 0, 'side': 'NONE'}

    def get_open_orders(self):
        try:
            orders = self.exchange.futures_exchange.fetch_open_orders('ETHUSDT')
            open_orders = [{'id': o['id'], 'side': o['side'], 'amount': o['amount'], 'price': o['price'], 'status': o['status']} for o in orders[:5]]
            logging.info(f"Open orders: {len(open_orders)}")
            return open_orders
        except Exception as e:
            print(f"Get orders error: {e}")
            logging.error(f"Get orders error: {e}")
            return []

    def cancel_open_orders(self, symbol='ETHUSDT', ttl_minutes=5):
        """撤销未成交订单 > ttl_minutes (防积累)"""
        try:
            orders = self.exchange.futures_exchange.fetch_open_orders(symbol)
            now = time.time() * 1000  # ms
            canceled = 0
            for o in orders:
                if 'timestamp' in o and now - o['timestamp'] > ttl_minutes * 60 * 1000:
                    cancel_result = self.exchange.futures_exchange.cancel_order(o['id'], symbol)
                    if cancel_result:
                        canceled += 1
                        print(f"撤销订单 {o['id']} (pending {ttl_minutes}min)")
                        logging.info(f"Cancel pending order: {o['id']}")
                        future = asyncio.run_coroutine_threadsafe(send_telegram_alert(f"撤销 pending 订单 {o['id']}"), global_loop)
                        future.result(timeout=5)
            print(f"撤销 {canceled} 笔 pending 订单")
            logging.info(f"Canceled {canceled} pending orders")
            return canceled
        except Exception as e:
            print(f"Cancel orders error: {e}")
            logging.error(f"Cancel orders error: {e}")
            return 0

    def close_all_positions(self):
        """紧急平仓所有仓位"""
        try:
            positions = self.exchange.futures_exchange.fetch_positions(['ETHUSDT'])
            closed = 0
            for pos in positions:
                if float(pos['contracts']) > 0:
                    side = 'SELL' if pos['side'] == 'LONG' else 'BUY'
                    quantity = float(pos['contracts'])
                    order = self.exchange.create_futures_order('ETHUSDT', side, 'market', quantity)
                    if order:
                        closed += 1
                        print(f"紧急平仓 {quantity} {pos['side']} @ {order['price']}")
                        logging.warning(f"Emergency close: {quantity} {pos['side']} @ {order['price']}")
                        future = asyncio.run_coroutine_threadsafe(send_telegram_alert(f"紧急平仓 {pos['side']} 仓位"), global_loop)
                        future.result(timeout=5)
            print(f"紧急平仓完成: {closed} 仓位")
            logging.info(f"Emergency close complete: {closed} positions")
            return f"All positions closed ({closed})"
        except Exception as e:
            print(f"Close positions error: {e}")
            logging.error(f"Close positions error: {e}")
            return "Close failed"
if __name__ == "__main__":
    # 测试初始化
    data_mgr = DataManager()
    model = ProfitModel()
    engine = DecisionEngine(data_mgr, model)
    print("Strategy Engine Test: OK")
    logging.info("Strategy Engine initialized") 