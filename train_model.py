import pandas as pd
from binance_exchange import BinanceExchange
from xgboost import XGBRegressor
import yaml
from sklearn.preprocessing import StandardScaler
from joblib import dump
import logging
import numpy as np
import os

# 配置日志
log_dir = 'logs'
if not os.path.exists(log_dir):
    os.makedirs(log_dir)
logging.basicConfig(filename=os.path.join(log_dir, 'train_model.log'), level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s')

try:
    with open('config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
except Exception as e:
    print(f"无法加载 config.yaml: {str(e)}")
    logging.error(f"无法加载 config.yaml: {str(e)}")
    raise

exchange = BinanceExchange()

def calculate_features(df):
    if df.empty:
        print("calculate_features: input empty")
        return df
    df = pd.DataFrame(df, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['close'] = df['close'].astype(float)
    df['returns'] = df['close'].pct_change(fill_method=None)  # 修复警告
    df['volatility'] = df['returns'].rolling(window=config['volatility_window']).std()
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    ema12 = df['close'].ewm(span=12, adjust=False).mean()
    ema26 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26
    df['ma'] = df['close'].rolling(window=config['ma_period']).mean()
    
    # 填充 NaN (ffill + bfill + 0)，保留数据
    df = df.ffill().bfill().fillna(0)
    print(f"calculate_features: output shape {df.shape}, NaN sum {df.isna().sum().sum()}")
    return df

def fetch_historical_data(symbol, timeframe='1h', limit=1000):
    print(f"Fetching data for {symbol}...")
    # 用期货数据
    ohlcv = exchange.fetch_futures_ohlcv(symbol.replace('_', ''), timeframe, limit)
    print(f"OHLCV length for {symbol}: {len(ohlcv)}")
    if not ohlcv:
        print(f"No data returned for {symbol}, trying spot...")
        ohlcv = exchange.fetch_ohlcv(symbol.replace('_', ''), timeframe, limit)
        print(f"Spot OHLCV length: {len(ohlcv)}")
    if not ohlcv:
        print(f"No data for {symbol}")
        return None
    df = pd.DataFrame(ohlcv)
    df['timestamp'] = pd.to_datetime(df[0], unit='ms')
    df = calculate_features(df)
    if df is None or df.empty:
        print(f"Features empty for {symbol}")
        return None
    # 跳过早期 NaN 行，取有效数据 (e.g., 后 80%)
    df = df.iloc[max(100, len(df)//5):]  # 跳过前 20%
    print(f"After skip NaN: shape {df.shape}")
    return df

def train_model():
    symbols = config['symbols']
    all_data = []
    for symbol in symbols:
        df = fetch_historical_data(symbol)
        print(f"df for {symbol}: {df.shape if df is not None else 'None'}")
        if df is not None and not df.empty:
            all_data.append(df)
        else:
            print(f"Skipping {symbol} due to empty data")
    
    if not all_data:
        print("No data available for training, using dummy data")
        # Dummy data (外层定义)
        dummy_df = pd.DataFrame({
            'returns': np.random.normal(0.001, 0.02, 1000),
            'rsi': np.random.uniform(30, 70, 1000),
            'macd': np.random.normal(0, 0.01, 1000),
            'ma': np.random.normal(0, 0.05, 1000),
            'volatility': np.random.uniform(0.01, 0.05, 1000)
        })
        data = dummy_df
    else:
        data = pd.concat(all_data, ignore_index=True)
        print(f"Concat data shape: {data.shape}")
        data = data.ffill().bfill().fillna(0)
        data = data.dropna(subset=['volatility'])  # 只 drop 目标 NaN
        print(f"After fill/dropna shape: {data.shape}")
        if data.empty:
            print("Data empty after fill/dropna, using dummy")
            dummy_df = pd.DataFrame({
                'returns': np.random.normal(0.001, 0.02, 1000),
                'rsi': np.random.uniform(30, 70, 1000),
                'macd': np.random.normal(0, 0.01, 1000),
                'ma': np.random.normal(0, 0.05, 1000),
                'volatility': np.random.uniform(0.01, 0.05, 1000)
            })
            data = dummy_df
    
    X = data[['returns', 'rsi', 'macd', 'ma']]
    y = data['volatility']
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = XGBRegressor(n_estimators=50, random_state=42)
    model.fit(X_scaled, y)
    
    os.makedirs('model', exist_ok=True)
    model.save_model(config['xgboost_model_path'])
    dump(scaler, 'model/scaler.joblib')
    print(f"Model saved to {config['xgboost_model_path']}")

if __name__ == "__main__":
    train_model()