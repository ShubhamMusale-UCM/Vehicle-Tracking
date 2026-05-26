import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
from sklearn.preprocessing import RobustScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, LSTM, Dense, Dropout,
                                     Bidirectional, Concatenate)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import tensorflow as tf
import joblib
import warnings
import os
from tensorflow.keras.utils import Sequence
import tensorflow as tf
print("TensorFlow version:", tf.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))
print("CUDA Available:", tf.test.is_built_with_cuda())

warnings.filterwarnings('ignore')

# ============================================================
# GPU CONFIGURATION
# ============================================================
print("\n[INFO] Configuring GPU...")
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        # Enable memory growth to avoid allocating all GPU memory at once
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"[INFO] ✅ Found {len(gpus)} GPU(s): {[gpu.name.split('/')[-1] for gpu in gpus]}")
        print("[INFO] GPU memory growth enabled")
        # Set GPU as preferred device
        tf.config.set_soft_device_placement(True)
        print("[INFO] Soft device placement enabled")
    except RuntimeError as e:
        print(f"[WARNING] GPU setup failed: {e}")
else:
    print("[INFO] ⚠️  No GPU found, using CPU (will be slower)")

# ============================================================
# CONFIGURATION
# ============================================================
CSV_FILE = 'data.csv'
MODEL_FILE = 'candle_predictor_v2.keras'
INPUT_WINDOW = 30  # more context → better volatility estimate
OUTPUT_WINDOW = 30
EPOCHS = 100
BATCH_SIZE = 64
VAL_SPLIT = 0.2
LR = 0.0005

# ============================================================
# KEY INSIGHT: CANDLE DECOMPOSITION
# ============================================================
TARGET_COLS = ['close_ret', 'body_pct', 'uw_pct', 'lw_pct']

# ============================================================
# DATA LOADING (FIXED & ROBUST VERSION)
# ============================================================
def load_data(path):
    print(f"[INFO] Loading {path} ...")

    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    try:
        # Attempt 1: Read with Python engine (more forgiving) and auto-separator
        df = pd.read_csv(path, sep=None, engine='python')
        
        # Check if the header was likely misread (e.g. inferred 3 cols, but data has 6)
        # or if column names are actually numbers (meaning no header existed)
        if len(df.columns) < 4 or all(str(col).replace('.', '').isdigit() for col in df.columns):
            raise ValueError("Header likely missing or malformed")

    except (pd.errors.ParserError, ValueError):
        print("[INFO] Header mismatch detected. Reloading with header=None...")
        # Attempt 2: Read without header
        df = pd.read_csv(path, header=None, sep=None, engine='python')

    # Normalize column names if they exist
    if isinstance(df.columns[0], str):
        df.columns = df.columns.str.strip().str.lower()

    # ─── COLUMN MAPPING STRATEGY ───
    # We need to find Open, High, Low, Close. 
    # If columns are named '0', '1', etc., we map by index.
    
    cols = df.columns.tolist()
    col_count = df.shape[1]
    
    # Map based on column count if standard names aren't found
    has_names = 'close' in cols and 'open' in cols
    
    if not has_names:
        print(f"[INFO] Auto-mapping {col_count} columns to OHLC...")
        if col_count == 4:
            # Assume: Open, High, Low, Close
            df.columns = ['open', 'high', 'low', 'close']
        elif col_count == 5:
            # Assume: Date, Open, High, Low, Close
            df.columns = ['date', 'open', 'high', 'low', 'close']
        elif col_count == 6:
            # Common MT4 format: Date, Time, Open, High, Low, Close
            df.columns = ['date_part', 'time_part', 'open', 'high', 'low', 'close']
            # Combine Date and Time
            df['date'] = df['date_part'].astype(str) + ' ' + df['time_part'].astype(str)
        elif col_count == 7:
            # Common format: Date, Time, Open, High, Low, Close, Volume
            df.columns = ['date_part', 'time_part', 'open', 'high', 'low', 'close', 'vol']
            df['date'] = df['date_part'].astype(str) + ' ' + df['time_part'].astype(str)
        else:
            # Fallback: Take the last 4 columns as OHLC
            print("[WARNING] Unusual column count. Taking last 4 columns as OHLC.")
            new_cols = [f'col_{i}' for i in range(col_count-4)] + ['open', 'high', 'low', 'close']
            df.columns = new_cols

    # ─── DATA CLEANING ───
    # Ensure OHLC are numeric
    for c in ['open', 'high', 'low', 'close']:
        if c not in df.columns:
            raise ValueError(f"Could not identify column '{c}' in data.")
        df[c] = pd.to_numeric(df[c], errors='coerce')

    # Create Date index if missing
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
    else:
        print("[INFO] No date column found. Generating synthetic timestamps.")
        df['date'] = pd.date_range(start='2023-01-01', periods=len(df), freq='1min')

    # Final cleanup
    df.dropna(subset=['open', 'high', 'low', 'close'], inplace=True)
    df.sort_values('date', inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"[INFO] {len(df):,} candles loaded successfully.")
    print(f"[INFO] Columns: {df.columns.tolist()}")

    return df

# ============================================================
# CANDLE DECOMPOSITION + FEATURES
# ============================================================
def prepare_data(df):
    """Decompose candles + add volatility-rich features."""
    df = df.copy()
    pc = df['close'].shift(1)

    # ── Target decomposition ──
    df['close_ret'] = ((df['close'] - pc) / pc).fillna(0)
    df['body_pct'] = ((df['close'] - df['open']) / pc).fillna(0)
    df['uw_pct'] = ((df['high'] - df[['open', 'close']].max(axis=1)) / pc).clip(lower=0).fillna(0)
    df['lw_pct'] = ((df[['open', 'close']].min(axis=1) - df['low']) / pc).clip(lower=0).fillna(0)

    # ── Price-structure features ──
    df['range_pct'] = (df['high'] - df['low']) / df['close']
    df['body_ratio'] = (abs(df['close'] - df['open']) / (df['high'] - df['low'] + 1e-10))

    # ── Multi-horizon returns ──
    for lag in [1, 2, 3, 5, 10]:
        df[f'ret{lag}'] = df['close'].pct_change(lag).fillna(0)

    # ── VOLATILITY FEATURES (critical for range prediction) ──
    ret1 = df['close'].pct_change().fillna(0)
    for w in [5, 10, 20]:
        df[f'vol{w}'] = ret1.rolling(w, min_periods=1).std()

    # ATR (Average True Range) — normalized by price
    tr = pd.concat([
        df['high'] - df['low'],
        (df['high'] - pc).abs(),
        (df['low'] - pc).abs()
    ], axis=1).max(axis=1)
    
    for w in [5, 10, 20]:
        df[f'atr{w}'] = tr.rolling(w, min_periods=1).mean() / df['close']

    # Recent average wick/range (teaches typical volatility)
    for w in [5, 10]:
        df[f'avg_uw{w}'] = df['uw_pct'].rolling(w, min_periods=1).mean()
        df[f'avg_lw{w}'] = df['lw_pct'].rolling(w, min_periods=1).mean()
        df[f'avg_range{w}'] = df['range_pct'].rolling(w, min_periods=1).mean()
        df[f'avg_body{w}'] = df['body_pct'].abs().rolling(w, min_periods=1).mean()

    # Bollinger Bandwidth
    sma20 = df['close'].rolling(20, min_periods=1).mean()
    std20 = df['close'].rolling(20, min_periods=1).std().fillna(0)
    df['bb_width'] = (2 * std20 / sma20).fillna(0)

    df.bfill(inplace=True)
    df.ffill(inplace=True)
    df = df.iloc[1:].reset_index(drop=True)
    return df

INPUT_COLS = [
    'close_ret', 'body_pct', 'uw_pct', 'lw_pct',
    'range_pct', 'body_ratio',
    'ret1', 'ret2', 'ret3', 'ret5', 'ret10',
    'vol5', 'vol10', 'vol20',
    'atr5', 'atr10', 'atr20',
    'avg_uw5', 'avg_uw10', 'avg_lw5', 'avg_lw10',
    'avg_range5', 'avg_range10', 'avg_body5', 'avg_body10',
    'bb_width'
]

# ============================================================
# SEQUENCES
# ============================================================
def create_sequences(inp, tgt, iw, ow):
    X, y = [], []
    # Ensure we don't go out of bounds
    if len(inp) < iw + ow:
        raise ValueError(f"Data length ({len(inp)}) is too short for INPUT_WINDOW ({iw}) + OUTPUT_WINDOW ({ow})")
        
    for i in range(len(inp) - iw - ow + 1):
        X.append(inp[i:i + iw])
        y.append(tgt[i + iw:i + iw + ow])
    return np.array(X), np.array(y)

class DataGenerator(Sequence):
    """Custom data generator to load data in batches and reduce memory usage"""
    def __init__(self, X, y, batch_size):
        self.X = X
        self.y = y
        self.batch_size = batch_size

    def __len__(self):
        return int(np.ceil(len(self.X) / self.batch_size))

    def __getitem__(self, index):
        start = index * self.batch_size
        end = (index + 1) * self.batch_size
        return self.X[start:end], self.y[start:end]

# ============================================================
# DUAL-HEAD MODEL: Direction + Volatility
# ============================================================
def build_model(input_shape, n_steps):
    inp = Input(shape=input_shape, name='input')

    # ── Shared backbone ──
    x = Bidirectional(LSTM(128, return_sequences=True))(inp)
    x = Dropout(0.3)(x)
    x = Bidirectional(LSTM(64, return_sequences=False))(x)
    x = Dropout(0.3)(x)
    shared = Dense(128, activation='relu')(x)

    # ── HEAD 1: Direction (close_ret + body_pct) ──
    d = Dense(64, activation='relu')(shared)
    d = Dropout(0.2)(d)
    d = Dense(n_steps * 2, activation='linear', name='direction')(d)

    # ── HEAD 2: Volatility (upper_wick + lower_wick) ──
    v = Dense(64, activation='relu')(shared)
    v = Dropout(0.2)(v)
    v = Dense(n_steps * 2, activation='softplus', name='volatility')(v)

    out = Concatenate()([d, v])  # (batch, n_steps × 4)
    model = Model(inputs=inp, outputs=out)

    # ── Custom loss: penalizes flat/underestimated ranges ──
    def range_aware_loss(y_true, y_pred):
        n = n_steps
        d_true, d_pred = y_true[:, :2 * n], y_pred[:, :2 * n]
        v_true, v_pred = y_true[:, 2 * n:], y_pred[:, 2 * n:]

        # Direction: standard Huber
        d_err = d_true - d_pred
        d_loss = tf.reduce_mean(tf.where(
            tf.abs(d_err) <= 1.0,
            0.5 * tf.square(d_err),
            tf.abs(d_err) - 0.5
        ))

        # Volatility: MSE
        v_loss = tf.reduce_mean(tf.square(v_true - v_pred))

        # CRITICAL: Extra penalty for UNDERESTIMATING volatility
        v_under = tf.reduce_mean(
            tf.square(tf.nn.relu(v_true - v_pred))
        )

        return d_loss + 3.0 * v_loss + 2.0 * v_under

    model.compile(optimizer=Adam(learning_rate=LR),
                  loss=range_aware_loss,
                  metrics=['mae'])
    return model

# ============================================================
# RECONSTRUCT: Decomposed predictions → Absolute OHLC
# ============================================================
def reconstruct_candles(pred_components, anchor_close, min_range_pct):
    candles = []
    prev_c = anchor_close

    for i in range(len(pred_components)):
        cr, bp, uw, lw = pred_components[i]

        # ── Volatility floor ──
        uw = max(abs(uw), min_range_pct * 0.3)
        lw = max(abs(lw), min_range_pct * 0.3)

        # ── Reconstruct absolute prices ──
        c = prev_c * (1 + cr)
        o = c - bp * prev_c
        h = max(o, c) + uw * prev_c  # guaranteed ≥ max(O,C)
        l = min(o, c) - lw * prev_c  # guaranteed ≤ min(O,C)

        candles.append([o, h, l, c])
        prev_c = c

    return np.array(candles)

# ============================================================
# CANDLESTICK PLOT HELPER
# ============================================================
def plot_candlesticks(ax, dates, O, H, L, C, cup='green', cdn='red', w=0.0004, alpha=1.0):
    for i in range(len(dates)):
        d = mdates.date2num(dates[i])
        o, h, l, c = O[i], H[i], L[i], C[i]
        col = cup if c >= o else cdn
        ax.plot([d, d], [l, h], color=col, lw=0.8, alpha=alpha)
        bb = min(o, c)
        bh = max(abs(c - o), 0.01) # Ensure body has min height
        ax.add_patch(Rectangle((d - w / 2, bb), w, bh, fc=col, ec=col, alpha=alpha))

# ============================================================
# MAIN PIPELINE
# ============================================================
def main():
    # ── LOAD & PREPARE ──
    df = load_data(CSV_FILE)
    df = df.head(100000)  # Load only the first 100,000 rows
    df = prepare_data(df)

    n_in = len(INPUT_COLS)
    print(f"[INFO] Input features: {n_in}")
    print(f"[INFO] Target components: {len(TARGET_COLS)} ({', '.join(TARGET_COLS)})")

    # ── SCALE (fit on TRAIN only) ──
    split_raw = int((1 - VAL_SPLIT) * len(df))
    
    if split_raw < INPUT_WINDOW + OUTPUT_WINDOW:
        raise ValueError("Dataset too small for the requested window sizes.")

    sc_in = RobustScaler()
    sc_tgt = RobustScaler()
    sc_in.fit(df[INPUT_COLS].values[:split_raw])
    sc_tgt.fit(df[TARGET_COLS].values[:split_raw])

    s_in = sc_in.transform(df[INPUT_COLS].values)
    s_tgt = sc_tgt.transform(df[TARGET_COLS].values)

    joblib.dump(sc_in, 'scaler_in.pkl')
    joblib.dump(sc_tgt, 'scaler_tgt.pkl')

    # ── SEQUENCES ──
    print("[INFO] Creating sequences ...")
    X, y = create_sequences(s_in, s_tgt, INPUT_WINDOW, OUTPUT_WINDOW)
    
    # y shape: (samples, 30, 4)
    # Rearrange: [close_ret×30, body×30, uw×30, lw×30] = (samples, 120)
    y_flat = np.concatenate([y[:, :, i] for i in range(4)], axis=1)

    split = int((1 - VAL_SPLIT) * len(X))
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y_flat[:split], y_flat[split:]
    print(f"[INFO] X: {X.shape} y: {y_flat.shape}")
    print(f"[INFO] Train: {len(X_tr):,} Val: {len(X_va):,}")

    # ── BUILD MODEL ──
    print(f"\n[INFO] Building model on {'GPU' if gpus else 'CPU'}...")
    
    # Use GPU context if available
    with tf.device('/GPU:0' if gpus else '/CPU:0'):
        model = build_model((INPUT_WINDOW, n_in), OUTPUT_WINDOW)
        
    model.summary()
    
    # Print device placement
    print(f"[INFO] Model created on: {'GPU' if gpus else 'CPU'}")

    # ── CALLBACKS ──
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-6, verbose=1)
    ]

    # ── TRAIN ──
    print(f"\n[INFO] Training on {'GPU' if gpus else 'CPU'}...")
    if gpus:
        print(f"[INFO] Expected speedup: 5-20x faster than CPU 🚀")
    
    train_gen = DataGenerator(X_tr, y_tr, BATCH_SIZE)
    val_gen = DataGenerator(X_va, y_va, BATCH_SIZE)

    # Training with GPU acceleration
    with tf.device('/GPU:0' if gpus else '/CPU:0'):
        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=EPOCHS,
            callbacks=callbacks,
            verbose=1
        )
    model.save(MODEL_FILE)
    print(f"[INFO] Model saved → {MODEL_FILE}")

    # ============================================================
    # PLOT 1: Training Curves
    # ============================================================
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
    a1.plot(history.history['loss'], label='Train')
    a1.plot(history.history['val_loss'], label='Val')
    a1.set_title('Loss (Range-Aware)')
    a1.legend()
    a1.grid(True)
    a2.plot(history.history['mae'], label='Train')
    a2.plot(history.history['val_mae'], label='Val')
    a2.set_title('MAE')
    a2.legend()
    a2.grid(True)
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=150)
    # plt.show() # Uncomment if running locally with display

    # ============================================================
    # PREDICT NEXT 30 CANDLES
    # ============================================================
    print("\n[INFO] Predicting next 30 candles ...")

    last_in = s_in[-INPUT_WINDOW:].reshape(1, INPUT_WINDOW, n_in)
    
    # Prediction with GPU acceleration
    with tf.device('/GPU:0' if gpus else '/CPU:0'):
        raw = model.predict(last_in, verbose=0)[0]

    n = OUTPUT_WINDOW
    comp_scaled = np.column_stack([
        raw[0:n],  # close_ret
        raw[n:2 * n],  # body_pct
        raw[2 * n:3 * n],  # upper_wick
        raw[3 * n:4 * n]  # lower_wick
    ])
    comp = sc_tgt.inverse_transform(comp_scaled)

    # Safety: wicks must be non-negative
    comp[:, 2] = np.abs(comp[:, 2])
    comp[:, 3] = np.abs(comp[:, 3])

    # Historical volatility floor
    hist_avg_range = df['range_pct'].iloc[-50:].mean()
    print(f"[INFO] Historical avg range %: {hist_avg_range * 100:.4f}%")
    print(f"[INFO] Predicted avg upper wick %: {comp[:, 2].mean() * 100:.4f}%")
    print(f"[INFO] Predicted avg lower wick %: {comp[:, 3].mean() * 100:.4f}%")

    # Reconstruct absolute OHLC
    anchor = df['close'].iloc[-1]
    pred_ohlc = reconstruct_candles(comp, anchor, hist_avg_range)

    # Build DataFrame
    last_dt = df['date'].iloc[-1]
    dates = pd.date_range(last_dt + pd.Timedelta(minutes=1), periods=n, freq='1min')
    pdf = pd.DataFrame(pred_ohlc, columns=['open', 'high', 'low', 'close'])
    pdf['date'] = dates
    pdf['range'] = pdf['high'] - pdf['low']

    # ── QUALITY METRICS ──
    avg_pred_range = pdf['range'].mean()
    avg_hist_range = (df['high'] - df['low']).iloc[-100:].mean()
    
    # Avoid division by zero
    range_ratio = avg_pred_range / avg_hist_range if avg_hist_range > 0 else 0

    violations = sum(
        (r['high'] < max(r['open'], r['close'])) or
        (r['low'] > min(r['open'], r['close'])) or
        (r['high'] < r['low'])
        for _, r in pdf.iterrows()
    )

    print(f"\n{'=' * 55}")
    print(f" QUALITY CHECK")
    print(f"{'=' * 55}")
    print(f" OHLC violations : {violations}")
    print(f" Avg predicted range : {avg_pred_range:.2f} pts")
    print(f" Avg historical range: {avg_hist_range:.2f} pts")
    print(f" Range ratio : {range_ratio:.2f}x {'✅' if 0.5 < range_ratio < 2.0 else '⚠️'}")
    print(f" Predicted H-L band : {pdf['low'].min():.2f} — {pdf['high'].max():.2f}")
    print(f"{'=' * 55}")

    print("\n===== PREDICTED NEXT 30 CANDLES =====")
    print(pdf[['date', 'open', 'high', 'low', 'close', 'range']].to_string(index=False))
    pdf.to_csv('predicted_candles.csv', index=False)
    print("[INFO] Saved predicted_candles.csv")

    # ============================================================
    # PLOT 2: CANDLESTICK — Last 30 actual + 30 predicted
    # ============================================================
    adf = df.iloc[-INPUT_WINDOW:].copy()

    fig, ax = plt.subplots(figsize=(24, 9))

    # Actual candles
    plot_candlesticks(ax,
                      adf['date'].dt.to_pydatetime(),
                      adf['open'].values, adf['high'].values,
                      adf['low'].values, adf['close'].values,
                      cup='#26a69a', cdn='#ef5350', w=0.0004)

    # Predicted candles
    plot_candlesticks(ax,
                      pdf['date'].dt.to_pydatetime(),
                      pdf['open'].values, pdf['high'].values,
                      pdf['low'].values, pdf['close'].values,
                      cup='#00bcd4', cdn='#ff9800', w=0.0004, alpha=0.85)

    # Range band
    ax.fill_between(pdf['date'], pdf['high'], pdf['low'],
                    alpha=0.18, color='cyan', label='Predicted Range Band')

    # Close line
    all_d = list(adf['date']) + list(pdf['date'])
    all_c = list(adf['close']) + list(pdf['close'])
    ax.plot(all_d[:INPUT_WINDOW], all_c[:INPUT_WINDOW], 'w-', lw=1.0, alpha=0.5)
    ax.plot(all_d[INPUT_WINDOW - 1:], all_c[INPUT_WINDOW - 1:], '--', color='yellow', lw=1.2, alpha=0.8,
            label='Predicted Close')

    # High/Low boundary lines
    ax.plot(pdf['date'], pdf['high'], '-', color='#00ff88', lw=0.8, alpha=0.6, label='Predicted High')
    ax.plot(pdf['date'], pdf['low'], '-', color='#ff4444', lw=0.8, alpha=0.6, label='Predicted Low')

    ax.axvline(x=last_dt, color='white', ls='--', lw=1.5, label='← Actual | Predicted →')

    ax.set_facecolor('#1e1e2f')
    fig.patch.set_facecolor('#1e1e2f')
    ax.tick_params(colors='white')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M\n%d-%b'))
    plt.xticks(fontsize=9, color='white')
    plt.yticks(fontsize=9, color='white')
    ax.set_title(
        f'CANDLE PREDICTION — Last {INPUT_WINDOW} (actual) → Next {OUTPUT_WINDOW} (predicted)\n'
        f'Avg Range: {avg_pred_range:.1f} pts | Historical: {avg_hist_range:.1f} pts',
        fontsize=13, color='white', fontweight='bold')
    ax.set_xlabel('Time', color='white')
    ax.set_ylabel('Price', color='white')
    ax.legend(loc='upper left', fontsize=9, facecolor='#2e2e3e', edgecolor='white', labelcolor='white')
    ax.grid(True, alpha=0.15, color='gray')
    plt.tight_layout()
    plt.savefig('prediction_candlestick.png', dpi=150, facecolor='#1e1e2f')
    print("[INFO] Saved prediction_candlestick.png")

    # ============================================================
    # PLOT 3: Range Comparison — Historical vs Predicted
    # ============================================================
    fig2, axes = plt.subplots(2, 1, figsize=(18, 10))

    # Top: close price with prediction band
    ax_top = axes[0]
    ax_top.plot(adf['date'], adf['close'], 'b-o', ms=4, label=f'Actual Close (last {INPUT_WINDOW})')
    ax_top.plot(pdf['date'], pdf['close'], 'r-o', ms=3, label=f'Predicted Close (next {OUTPUT_WINDOW})')
    ax_top.fill_between(pdf['date'], pdf['high'], pdf['low'], alpha=0.2, color='orange',
                        label='Predicted High-Low Range')
    ax_top.axvline(x=last_dt, color='green', ls='--', lw=1.5)
    ax_top.set_title('Close Price with Prediction Range Band', fontsize=13)
    ax_top.legend(fontsize=10)
    ax_top.grid(True, alpha=0.3)

    # Bottom: per-candle range bars
    ax_bot = axes[1]
    hist_ranges = (df['high'] - df['low']).iloc[-60:].values
    pred_ranges = (pdf['high'] - pdf['low']).values

    # Adjust x-axis for historical ranges
    hist_x = range(-len(hist_ranges), 0)
    
    ax_bot.bar(hist_x, hist_ranges, color='steelblue', alpha=0.7, label='Historical Range')
    ax_bot.bar(range(0, OUTPUT_WINDOW), pred_ranges, color='orange', alpha=0.7, label='Predicted Range')
    ax_bot.axvline(x=0, color='red', ls='--', lw=2)
    ax_bot.axhline(y=avg_hist_range, color='steelblue', ls=':', lw=1.5, label=f'Hist Avg: {avg_hist_range:.1f}')
    ax_bot.axhline(y=avg_pred_range, color='orange', ls=':', lw=1.5, label=f'Pred Avg: {avg_pred_range:.1f}')
    ax_bot.set_title('Per-Candle Range: Historical vs Predicted', fontsize=13)
    ax_bot.set_xlabel('Candle Index (negative = past, positive = future)')
    ax_bot.set_ylabel('High − Low (points)')
    ax_bot.legend(fontsize=10)
    ax_bot.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('range_comparison.png', dpi=150)
    print("[INFO] Saved range_comparison.png")

    print("\n✅ DONE — All outputs saved!")

if __name__ == '__main__':
    main()