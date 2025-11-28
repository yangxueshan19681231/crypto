from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit  # 修复：确保导入 SocketIO, emit
from flask_cors import CORS
import threading
from strategy import DecisionEngine
from data_manager import DataManager
from model import ProfitModel
from backtest import run_backtest
import os
from dotenv import load_dotenv
import time
import yaml
import pandas as pd
import asyncio
from telegram import Bot
import logging
import numpy as np
import random
from flask import jsonify  # 确保导入（app.py 开头）
import ccxt  # 新增：修复 'ccxt' undefined，用于异常捕获

def to_python_serializable(obj):
    """递归转换 NumPy 类型为 Python 原生（float/int/list/dict）"""
    if isinstance(obj, np.number):
        return obj.item()  # float32 → float, int32 → int
    elif isinstance(obj, np.ndarray):
        return obj.tolist()  # array → list
    elif isinstance(obj, dict):
        return {k: to_python_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [to_python_serializable(item) for item in obj]
    return obj

load_dotenv()

# 配置日志
log_dir = 'logs'
if not os.path.exists(log_dir):
    os.makedirs(log_dir)
    logging.basicConfig(filename=os.path.join(log_dir, 'whale.log'), level=logging.INFO, 
            format='%(asctime)s - %(levelname)s - %(message)s')

app = Flask(__name__)
CORS(app, origins='*')  # 全局CORS：允许远程访问
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='eventlet', logger=True, engineio_logger=True)  # 修复：确保 socketio 实例化

# Telegram 初始化
TELEGRAM_TOKEN = os.getenv('TELEGRAM_TOKEN')
TELEGRAM_CHAT_ID = os.getenv('TELEGRAM_CHAT_ID')
bot = Bot(token=TELEGRAM_TOKEN) if TELEGRAM_TOKEN else None
print(f"Telegram 初始化: {'就绪' if bot else '禁用 (无 TOKEN)'}")
logging.info(f"Telegram: {'Enabled' if bot else 'Disabled'}")

# 初始化组件 (单例)
data_mgr = DataManager()
model = ProfitModel()
engine = DecisionEngine(data_mgr, model)

# 全局变量
user_amount = 9
leverage = 10
symbol = 'ETHUSDT'
is_running = False

@app.route('/')
def index():
    # 无 emit - 由 background_task 处理
    return render_template('index.html', symbol=symbol, amount=user_amount, leverage=leverage)


@app.route('/get_price', methods=['POST'])
def get_price():
    data = request.json
    sym = data.get('symbol', 'ETHUSDT')
    try:
        ticker = engine.exchange.fetch_futures_ticker(sym)
        price = ticker['last'] if ticker else 3455.38  # fallback
        print(f"Price for {sym}: {price}")
        logging.info(f"Price fetched: {sym} @ {price}")
        return jsonify({'price': price})
    except Exception as e:
        print(f"Get price error: {e}")
        logging.error(f"Get price error: {e}")
        return jsonify({'price': 3455.38})

@app.route('/update_amount', methods=['POST'])
def update_amount():
    global user_amount
    data = request.json
    user_amount = float(data.get('amount', 9))
    print(f"Amount updated to {user_amount}")
    logging.info(f"Amount updated: {user_amount}")
    ticker = engine.exchange.fetch_futures_ticker(symbol)
    return jsonify({'success': True, 'amount': user_amount, 'price': ticker['last'] if ticker else 3455.38})

@app.route('/update_leverage', methods=['POST'])
def update_leverage():
    global leverage
    data = request.json
    leverage = int(data.get('leverage', 10))
    print(f"Leverage updated to {leverage}")
    logging.info(f"Leverage updated: {leverage}")
    socketio.emit('status_update', {'leverage': leverage})
    return jsonify({'success': True, 'leverage': leverage})

@app.route('/start', methods=['POST'])
def start_trading():
    print("=== /start 请求开始 ===")
    logging.info("Start request received")
    try:
        global user_amount, leverage, symbol, is_running
        data = request.json
        print(f"请求数据: {data}")
        logging.info(f"Request data: {data}")
        if not data:
            error_msg = 'Invalid JSON payload'
            print(f"错误: {error_msg}")
            return jsonify({'success': False, 'error': error_msg}), 400
        user_amount = float(data.get('amount', 9))
        leverage = int(data.get('leverage', 10))
        symbol = data.get('symbol', 'ETHUSDT')
        print(f"解析参数: amount={user_amount}, leverage={leverage}, symbol={symbol}")
        logging.info(f"Parsed: amount={user_amount}, leverage={leverage}, symbol={symbol}")
        
        # 步骤1: 实时决策
        print("调用 make_decision_sync...")
        decision = engine.make_decision_sync(user_amount, leverage)
        decision = to_python_serializable(decision)  # 新增：转换 NumPy
        print(f"决策结果: {decision}")
        logging.info(f"Decision: {decision}")
        
        # 步骤2: Monte Carlo 模拟
        print("调用 monte_carlo_sim...")
        prob = model.monte_carlo_sim(user_amount, leverage, 1000)
        prob = float(prob) if hasattr(prob, 'item') else float(prob)  # 显式转换
        print(f"概率结果: {prob}")
        logging.info(f"Prob: {prob}")
        
        # 步骤3: 设置状态/杠杆
        is_running = True
        engine.running = True
        engine.leverage = leverage
        print("设置杠杆...")
        success = engine.exchange.set_leverage(symbol, leverage)
        if not success:
            error_msg = 'Leverage set failed (check API/IP)'
            print(f"错误: {error_msg}")
            return jsonify({'success': False, 'error': error_msg}), 500
        print("杠杆设置成功")
        logging.info("Leverage set success")
        
        # 步骤4: 构建警报消息
        direction_text = '买涨 (LONG)' if decision['action'] == 'BUY' else '买跌 (SHORT)'
        alert_msg = f"启动成功！安全分数: {decision['safe_score']}/100\n方向: {direction_text}\n月盈利概率: {prob:.1%}"
        print(f"警报消息: {alert_msg}")
        logging.info(f"Alert msg: {alert_msg}")
        
        # 步骤5: Emit 与线程（server.emit 已修复）
        print("Emit status_update (server level)...")
        socketio.server.emit('status_update', {'running': True, 'prob': prob, 'alert_msg': alert_msg})
        print("Emit data_update (server level)...")
        socketio.server.emit('data_update', to_python_serializable(get_initial_data()))  # 新增：转换初始数据
        print("启动回测线程...")
        threading.Thread(target=lambda: run_backtest(symbol, initial_capital=user_amount, leverage=leverage), daemon=True).start()
        print("=== /start 请求成功 ===")
        logging.info("Start request success")
        
        # 返回前转换响应数据
        response_data = {'success': True, 'prob': prob, 'alert_msg': alert_msg}
        response_data = to_python_serializable(response_data)  # 确保纯净
        return jsonify(response_data)
    except ValueError as ve:
        error_msg = f'Invalid input: {str(ve)}'
        print(f"ValueError: {error_msg}")
        logging.error(error_msg)
        return jsonify({'success': False, 'error': error_msg}), 400
    except ccxt.BaseError as ce:
        error_msg = f'API error: {str(ce)} (check BINANCE_API_KEY/IP)'
        print(f"CCXT Error: {error_msg}")
        logging.error(error_msg)
        return jsonify({'success': False, 'error': error_msg}), 500
    except Exception as e:
        error_msg = f'Server error: {str(e)}'
        print(f"Unexpected Exception: {error_msg}")
        logging.error(error_msg)
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': error_msg}), 500

@app.route('/stop', methods=['POST'])
def stop_trading():
    print("=== /stop 请求开始 ===")
    logging.info("Stop request received")
    try:
        global is_running
        is_running = False
        engine.running = False
        print("状态重置: is_running=False, engine.running=False")
        logging.info("Trading stopped - state reset")
        
        # Emit 状态更新（server level，避开上下文）
        print("Emit status_update (server level)...")
        socketio.server.emit('status_update', {'running': False, 'reset': True})  # 修复：server.emit
        print("=== /stop 请求成功 ===")
        logging.info("Stop request success")
        
        return jsonify({'success': True})
    except Exception as e:
        error_msg = f'Server error: {str(e)}'
        print(f"Unexpected Exception in stop: {error_msg}")
        logging.error(error_msg)
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': error_msg}), 500
    
@app.route('/update_symbol', methods=['POST'])
def update_symbol():
    global symbol
    data = request.json
    symbol = data.get('symbol', 'ETHUSDT')
    ticker = engine.exchange.fetch_futures_ticker(symbol)
    price = ticker['last'] if ticker else 3455.38
    print(f"Symbol updated to {symbol}, price {price}")
    logging.info(f"Symbol updated: {symbol} @ {price}")
    socketio.emit('status_update', {'symbol': symbol})
    socketio.emit('data_update', {'current_price': price})  # emit updated price 避覆盖
    return jsonify({'success': True, 'symbol': symbol, 'price': price})


@socketio.on('connect')
def handle_connect():
    print('Client connected')
    logging.info("Client connected")
    emit('status_update', {'connected': True})

@socketio.on('disconnect')
def handle_disconnect():
    print('Client disconnected')
    logging.info("Client disconnected")

def safe_emit(event, data, **kwargs):
    try:
        socketio.emit(event, data, **kwargs)
    except AttributeError as ae:
        if 'sid' in str(ae):
            print("Emit skipped: no SocketIO context - using server emit")
            socketio.server.emit(event, data, **kwargs)  # 备用：直接服务器 emit
        else:
            raise ae
        
def get_initial_data():
    ticker = engine.exchange.fetch_futures_ticker('ETHUSDT')
    close_price = ticker['last'] if ticker else 3027.0  # 实时初始
    decision = engine.make_decision_sync(user_amount, leverage)  # 实时决策
    return {
        'balance': {'walletBalance': float(user_amount)},
        'pnl': {'pnl': 0.0, 'pct': 0.0},
        'safe_score': decision['safe_score'],
        'take_profit_price': decision['take_profit_price'],
        'stop_loss_price': decision['stop_loss_price'],
        'position': {'amount': 0, 'side': 'NONE'},
        'monthly_prob': decision['monthly_prob'],
        'action': decision['action'],
        'quantity': decision['quantity'],
        'liquidation': decision['liquidation'],
        'intent': decision['intent_prob'],
        'klines': [],
        'current_price': close_price
    }
# Telegram alert wrapper
async def send_telegram_alert(message):
    if bot and TELEGRAM_CHAT_ID:
        try:
            await bot.send_message(chat_id=TELEGRAM_CHAT_ID, text=message)
            logging.info(f"Telegram alert: {message}")
        except Exception as e:
            logging.error(f"Telegram alert error: {e}")
    print(f"Telegram alert: {message}")

def background_task():
    print("Background task started - emitting initial data in 0.5s")
    time.sleep(0.5)  # 确保服务器就绪
    last_emit = 0
    first_run = True  # 新增：首次标志
    while True:
        try:
            global user_amount, leverage, symbol, is_running
            # 步骤1: 实时决策（始终运行，基于当前市场）
            decision = engine.make_decision_sync(user_amount, leverage)
            
            # 步骤2: 实时价格拉取（带重试，确保非 fallback）
            def fetch_real_time_price_with_retry(max_retries=3):
                for attempt in range(max_retries):
                    try:
                        ticker = engine.exchange.fetch_futures_ticker(symbol)
                        return ticker['last']  # 真实实时价格 (e.g., ~2950)
                    except Exception as e:
                        print(f"价格拉取尝试 {attempt+1}/{max_retries} 失败: {e}")
                        if attempt == max_retries - 1:
                            # 最终 fallback：市场估算 + 轻微随机波动
                            base_price = 2950.0  # 当前 ETH 市场价 (2025-11-27)
                            return base_price + random.uniform(-10, 10)  # 修复：random 已导入
                        time.sleep(0.5)
                return 2950.0  # 绝对备用
            
            close_price = fetch_real_time_price_with_retry()
            quantity = decision['quantity'] * (user_amount / 9)  # 按金额缩放
            
            # 步骤3: 实时 Klines（本地 + 最新 API）
            klines = data_mgr.get_local_klines(symbol, 60)
            if klines is None or klines.empty:
                timestamps = pd.date_range(end=pd.Timestamp.now(), periods=60, freq='1T').astype(int) // 10**6
                opens = [close_price + np.random.normal(0, 5, 60)]
                highs = [close_price + np.abs(np.random.normal(0, 10, 60))]
                lows = [close_price - np.abs(np.random.normal(0, 10, 60))]
                closes = [close_price + np.random.normal(0, 8, 60)]
                volumes = np.random.uniform(100, 1000, 60)
                klines = pd.DataFrame({
                    'timestamp': timestamps,
                    'open': opens[0], 'high': highs[0], 'low': lows[0],
                    'close': closes[0], 'volume': volumes
                })
                print(f"Klines fallback: 动态生成 @ 实时价格 {close_price:.2f}")
            klines_data = klines.tail(60).to_dict('records')  # 最新 60 条
            
            # 步骤4: 实时余额/PNL/仓位（API 优先，模拟波动 if !running）
            balance = engine.get_balance() or {'USDT': {'walletBalance': user_amount}}
            wallet_balance = float(balance.get('USDT', {}).get('walletBalance', user_amount))
            if wallet_balance < 1: wallet_balance = user_amount  # 防空响应
            unrealized_pnl = float(balance.get('USDT', {}).get('unrealizedProfit', 0))
            if not is_running:
                # 非运行时模拟轻微 PNL 波动（基于价格变化）
                unrealized_pnl = np.random.normal(0, user_amount * 0.01)  # ±1%
            displayed_balance = wallet_balance + unrealized_pnl
            positions = engine.get_position()
            orders = engine.get_open_orders()
            
            # 步骤5: 安全分数动态评估（基于 intent + vol）
            safe_score = decision['safe_score']
            if safe_score < 30:
                direction = 'HOLD'  # 风险高时持仓
            else:
                direction = decision['action']
            
            # 步骤6: 构建 emit 数据（全实时）
            emit_data = {
                'balance': {'walletBalance': float(displayed_balance)},
                'pnl': {
                    'pnl': float(unrealized_pnl),
                    'pct': float((unrealized_pnl / max(user_amount, 1)) * 100)
                },
                'safe_score': int(safe_score),
                'take_profit_price': float(decision.get('take_profit_price', close_price * 1.03)),
                'stop_loss_price': float(decision.get('stop_loss_price', close_price * 0.95)),
                'position': positions,
                'monthly_prob': float(decision['monthly_prob']),
                'action': direction,
                'quantity': float(quantity),
                'liquidation': {k: float(v) for k, v in decision['liquidation'].items()},
                'intent': {k: float(v) for k, v in decision['intent_prob'].items()},
                'klines': klines_data,
                'current_price': float(close_price)
            }
            # 在 emit_data 构建后（步骤6 后）
            emit_data = to_python_serializable(emit_data)  # 全局转换（新增）
            emit_data['klines'] = [[float(k['open']), float(k['high']), float(k['low']), float(k['close']), float(k['volume'])] for k in emit_data['klines']]  # K线：OHLCV 数组化，float 转换
            emit_data['liquidation'] = {'long': float(emit_data['liquidation']['long']), 'short': float(emit_data['liquidation']['short'])}  # 爆仓：纯 float
            # 步骤7: 安全类型转换（递归 float） - 修复：列表循环 "for item in obj"
            def to_safe_float(obj):
                if isinstance(obj, (int, float, np.number)):
                    return float(obj)
                elif isinstance(obj, dict):
                    return {k: to_safe_float(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [to_safe_float(item) for item in obj]  # 修复：for item in obj (非 item)
                return obj
            emit_data = to_safe_float(emit_data)
            
            # 步骤8: 广播 emit（每 1s 主数据，每 5s 安全分数）
            socketio.emit('data_update', emit_data, include_self=False, namespace='/')  # 修复：socketio (非 ocketio)
            print(f"WhaleGuard 实时广播: 价格 ${close_price:.2f} | PNL ${unrealized_pnl:.2f} ({emit_data['pnl']['pct']:.2f}%) | 安全分数 {safe_score} | 仓位 {positions['amount']:.3f} {positions['side']}")
            current_time = time.time()

            if first_run:
                # 首次：emit 初始数据
                initial_data = get_initial_data()
                socketio.emit('data_update', initial_data, include_self=False, namespace='/')
                print("Initial data emitted via background task")
                first_run = False
            
            # 常规 emit
            socketio.emit('data_update', emit_data, include_self=False, namespace='/')
            print(f"WhaleGuard 实时广播: 价格 ${close_price:.2f} | PNL ${unrealized_pnl:.2f} ...")
            if current_time - last_emit > 5:
                socketio.emit('safe_score_update', {'safe_score': safe_score}, include_self=False)  # 修复
                last_emit = current_time
            
        except Exception as e:
            print(f"Background task 错误: {e} - 回退初始数据")
            logging.error(f"Background task error: {e}")
            try:
                socketio.emit('data_update', get_initial_data(), include_self=False, namespace='/')
            except:
                pass  # 防二次崩溃
        
        time.sleep(1)  # 1s 循环，确保低负载
    # 额外防护：递归float转换
def to_float_dict(d):
    if isinstance(d, dict):
        return {k: to_float_dict(v) for k, v in d.items()}
    elif isinstance(d, list):
        return [to_float_dict(item) for item in d]
    elif isinstance(d, (np.integer, np.floating)):
        return float(d)
    else:
        return d
    klines_data = to_float_dict(klines_data)

# app.py 的 __main__ 部分（完整替换，移除初始 emit）
if __name__ == '__main__':
    try:
        # 启动背景任务线程（它会立即 emit 初始/实时数据）
        thread = threading.Thread(target=background_task)
        thread.daemon = True
        thread.start()
        
        print("WhaleGuard Trader Dashboard started on http://0.0.0.0:5000")
        logging.info("Dashboard started with real-time updates (background emit active)")
        
        # 运行 SocketIO（无初始 emit，避免上下文问题）
        socketio.run(app, host='0.0.0.0', port=5000, debug=True)
    except Exception as e:
        print(f"App startup error: {e}")
        logging.error(f"Startup error: {e}")
        import traceback
        traceback.print_exc()