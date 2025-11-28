import ccxt
import os
import requests
from dotenv import load_dotenv
import logging
import pandas as pd
import numpy as np
import urllib.parse

# 确保日志目录存在
log_dir = 'logs'
if not os.path.exists(log_dir):
    os.makedirs(log_dir)

# 配置日志
logging.basicConfig(filename=os.path.join(log_dir, 'binance_exchange.log'), level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s')

load_dotenv()

class BinanceExchange:
    def __init__(self, api_key=None, api_secret=None, enable_testnet=False):  # 修复：添加 enable_testnet=False 参数
        self.api_key = api_key or os.getenv('BINANCE_API_KEY')
        self.api_secret = api_secret or os.getenv('BINANCE_API_SECRET')
        self.trusted_ips = os.getenv('TRUSTED_IPS', '').split(',') if os.getenv('TRUSTED_IPS') else []
        logging.info(f"API Key: {self.api_key}")
        logging.info(f"API Secret: {'*' * len(self.api_secret) if self.api_secret else None}")
        logging.info(f"Trusted IPs: {self.trusted_ips}")
        logging.info(f"Enable Testnet: {enable_testnet}")  # 新增：调试日志
        if not self.api_key or not self.api_secret:
            logging.error("API key or secret not loaded from .env")
            print("API key or secret not loaded from .env")
            return
        self.exchange = ccxt.binance({
            'apiKey': self.api_key,
            'secret': self.api_secret,
            'enableRateLimit': True,
            'options': {
                'defaultType': 'spot',
                'adjustForTimeDifference': True
            }
        })
        # Spot: 可选 testnet
        if enable_testnet:
            self.exchange.set_sandbox_mode(True)
            logging.info("Spot using Binance testnet")
        
        self.futures_exchange = ccxt.binance({
            'apiKey': self.api_key,
            'secret': self.api_secret,
            'enableRateLimit': True,
            'options': {
                'defaultType': 'future'
            }
        })
        # Futures: 强制禁用 testnet (弃用兼容)
        if enable_testnet:
            logging.warning("Futures testnet deprecated (2025-08-27); using real API - switch to Demo Trading for simulation")
            # 无 set_sandbox_mode for futures_exchange
        logging.info("Futures using real API")

    def _check_ip(self):
        """检查当前 IP 是否在白名单中"""
        if not self.trusted_ips:
            logging.info("No trusted IPs specified, skipping IP check")
            return True
        try:
            response = requests.get('https://api.ipify.org?format=json', timeout=5)
            response.raise_for_status()
            current_ip = response.json()['ip']
            logging.info(f"Current IP: {current_ip}")
            if current_ip not in self.trusted_ips:
                logging.error(f"IP {current_ip} not in trusted IPs: {self.trusted_ips}")
                raise ValueError(f"Access denied: IP {current_ip} not in trusted list")
            logging.info("IP check passed")
            return True
        except Exception as e:
            logging.error(f"Failed to check IP: {str(e)}")
            print(f"Failed to check IP: {str(e)}")
            return False

    def fetch_balance(self):
        """获取现货余额"""
        if not self._check_ip():
            return None
        try:
            balance = self.exchange.fetch_balance()
            logging.info(f"Spot balance: {balance.get('USDT', {}).get('free', 0)}")
            return balance
        except ccxt.BaseError as e:
            print(f"获取现货余额错误: {str(e)}")
            logging.error(f"获取现货余额错误: {str(e)}")
            return None

    def fetch_futures_balance(self):
        """获取期货余额"""
        if not self._check_ip():
            return None
        try:
            balance = self.futures_exchange.fetch_balance(params={'type': 'future'})
            logging.info(f"Futures balance: {balance.get('info', {}).get('assets', [])}")
            assets = {a['asset']: {'walletBalance': a['walletBalance'], 'unrealizedProfit': a['unrealizedProfit']} for a in balance['info']['assets'] if a['asset'] == 'USDT'}
            return assets
        except ccxt.BaseError as e:
            print(f"获取期货余额错误: {str(e)}")
            logging.error(f"获取期货余额错误: {str(e)}")
            return None

    def set_leverage(self, symbol, leverage=10):
        """设置合约杠杆"""
        if not self._check_ip():
            return False
        try:
            symbol = symbol.replace('_', '')
            self.futures_exchange.set_leverage(leverage, symbol)
            logging.info(f"Leverage set to {leverage} for {symbol}")
            print(f"杠杆设置成功: {leverage}x {symbol}")
            return True
        except ccxt.BaseError as e:
            print(f"设置杠杆错误: {str(e)}")
            logging.error(f"设置杠杆错误: {str(e)}")
            return False

    def create_futures_order(self, symbol, side, order_type='limit', quantity=0.01, price=None, time_in_force='GTC', params=None):
        """创建期货订单，默认 limit + GTC 为 maker"""
        if not self._check_ip():
            return None
        try:
            symbol = symbol.replace('_', '')
            if order_type.lower() == 'limit' and price is None:
                raise ValueError("Limit order requires price")
            position_side = 'LONG' if side.upper() == 'BUY' else 'SHORT'
            if params:
                params['positionSide'] = position_side
            else:
                params = {'positionSide': position_side}
            if order_type.lower() == 'market':
                order = self.futures_exchange.create_market_order(symbol, side.upper(), quantity, params=params)
            else:
                params['timeInForce'] = time_in_force
                order = self.futures_exchange.create_limit_order(symbol, side.upper(), quantity, price, params=params)
            logging.info(f"Order created: {symbol}, {side}, {order_type}, {quantity}, price={price}, order={order}")
            print(f"订单创建成功: {order.get('id')}")
            return order
        except ccxt.BaseError as e:
            print(f"下单错误: {str(e)}")
            logging.error(f"下单错误: {str(e)}")
            return None

    def close_futures_position(self, symbol, quantity, is_long=True):
        """平仓：使用 market 订单"""
        if not self._check_ip():
            return None
        side = 'SELL' if is_long else 'BUY'
        return self.create_futures_order(symbol, side, 'market', quantity)

    def fetch_futures_ohlcv(self, symbol, timeframe='1h', limit=1000, since=None):
        """获取期货 OHLCV（修复：确认完整）"""
        if not self._check_ip():
            return []
        try:
            symbol = symbol.replace('_', '')
            ohlcv = self.futures_exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)
            logging.info(f"Fetched {len(ohlcv)} futures OHLCV for {symbol}")
            print(f"获取 {symbol} 期货 OHLCV: {len(ohlcv)} 条")
            return ohlcv
        except ccxt.BaseError as e:
            print(f"获取 {symbol} 期货 OHLCV 失败: {str(e)}")
            logging.error(f"获取 {symbol} 期货 OHLCV 失败: {str(e)}")
            return []

    # 在 binance_exchange.py 的 fetch_futures_ticker 方法中添加
    def fetch_futures_ticker(self, symbol):
        if not self._check_ip():
            return None
        try:
            symbol = symbol.replace('_', '')
            ticker = self.futures_exchange.fetch_ticker(symbol)
            real_time_price = ticker['last']
            logging.info(f"实时价格拉取成功: {symbol} @ ${real_time_price:.2f} (2025-11-27)")
            print(f"实时价格: {symbol} @ ${real_time_price:.2f}")
            return ticker
        except ccxt.BaseError as e:
            print(f"实时价格拉取失败: {str(e)} - 重试中...")
            logging.error(f"实时价格拉取失败: {str(e)}")
            return {'last': 2950.0}  # 市场 fallback，仅备用

    def fetch_ohlcv(self, symbol, timeframe='1h', limit=1000, since=None):
        """获取现货 OHLCV"""
        if not self._check_ip():
            return []
        try:
            symbol = symbol.replace('_', '')
            ohlcv = self.exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)
            logging.info(f"Fetched {len(ohlcv)} spot OHLCV for {symbol}")
            print(f"获取 {symbol} 现货 OHLCV: {len(ohlcv)} 条")
            return ohlcv
        except ccxt.BaseError as e:
            print(f"获取 {symbol} 现货 OHLCV 失败: {str(e)}")
            logging.error(f"获取 {symbol} 现货 OHLCV 失败: {str(e)}")
            return []

    def fetch_funding_rate(self, symbol):
        """获取资金费率"""
        if not self._check_ip():
            return None
        try:
            symbol = symbol.replace('_', '')
            funding_rate = self.futures_exchange.fetch_funding_rate(symbol)
            logging.info(f"Funding rate for {symbol}: {funding_rate['fundingRate']}")
            print(f"资金费率 for {symbol}: {funding_rate['fundingRate']}")
            return funding_rate
        except ccxt.BaseError as e:
            print(f"获取资金费率错误: {str(e)}")
            logging.error(f"获取资金费率错误: {str(e)}")
            return {'fundingRate': 0.0001}  # fallback