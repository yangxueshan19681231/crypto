import xgboost as xgb
import numpy as np
import pandas as pd
import os

class ProfitModel:
    def __init__(self):
        self.model = xgb.XGBRegressor(n_estimators=50, random_state=42)
        self.load_model()

    def load_model(self):
        model_path = 'model/xgboost_volatility.json'
        if os.path.exists(model_path):
            self.model.load_model(model_path)
            print("Model loaded")
        else:
            print("No model, using dummy training")
            self.train_dummy()

    def train_dummy(self):
        dummy_df = pd.DataFrame({
            'returns': np.random.normal(0.001, 0.02, 1000),
            'rsi': np.random.uniform(30, 70, 1000),
            'macd': np.random.normal(0, 0.01, 1000),
            'ma': np.random.normal(0, 0.05, 1000),
            'volatility': np.random.uniform(0.01, 0.05, 1000)
        })
        X = dummy_df[['returns', 'rsi', 'macd', 'ma']]
        y = dummy_df['volatility']
        self.model.fit(X, y)
        os.makedirs('model', exist_ok=True)
        self.model.save_model('model/xgboost_volatility.json')

    def compute_rsi(self, close, window=14):
        """Pandas RSI 实现"""
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(window=window).mean()
        avg_loss = loss.rolling(window=window).mean()
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        rsi = rsi.fillna(50)
        rsi = rsi.where(avg_loss != 0, 100)
        return rsi

    def compute_ma(self, close, window=20):
        """Pandas MA 实现"""
        return close.rolling(window=window).mean()

    def predict(self, klines, liquidation, whale):
        if klines.empty:
            klines = pd.DataFrame({'close': [4088] * 60})  # 更新 fallback ~4088
        df = klines.copy()
        df['returns'] = df['close'].pct_change()
        df['rsi'] = self.compute_rsi(df['close'], 14)
        df['ma'] = self.compute_ma(df['close'], 20)
        ema12 = df['close'].ewm(span=12, adjust=False).mean()
        ema26 = df['close'].ewm(span=26, adjust=False).mean()
        df['macd'] = ema12 - ema26
        features = pd.DataFrame({
            'returns': [df['returns'].iloc[-1] if len(df['returns']) > 0 else 0],
            'rsi': [df['rsi'].iloc[-1] if len(df['rsi']) > 0 else 50],
            'macd': [df['macd'].iloc[-1] if len(df['macd']) > 0 else 0],
            'ma': [df['ma'].iloc[-1] if len(df['ma']) > 0 else df['close'].iloc[-1]]
        })
        volatility = self.model.predict(features)[0]
        # 增强：liq_ratio 联动
        liq_ratio = liquidation['long'] / (liquidation['long'] + liquidation['short'])
        long_prob = 0.5 + (0.5 * np.tanh(volatility - 0.02)) + (0.2 * liq_ratio)
        long_prob = np.clip(long_prob, 0, 1)
        return {'intent': {'long': long_prob, 'short': 1 - long_prob}}

    def monte_carlo_sim(self, amount, leverage, n_sims=1000):
        """新增：调试 print"""
        returns = np.random.normal(0.0033, 0.02, n_sims * 22)  # 日 0.33% 均值
        monthly_returns = returns.reshape(n_sims, 22).sum(axis=1)
        prob = np.mean(monthly_returns > 0.10)
        print(f"Monte Carlo prob: {prob:.3f} (amount={amount}, leverage={leverage})")
        return prob