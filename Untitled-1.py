"""
====================================================================
Speech Emotion Recognition — Faz 2 Pipeline
====================================================================
Bağımlılıklar:
    pip install librosa scikit-learn xgboost optuna imbalanced-learn

Kullanım:
    python ser_phase2_pipeline.py

Beklenen dosya yapısı:
    data/
        raw/          <- ham .wav dosyaları
        features.npy  <- (opsiyonel) önceden çıkarılmış 286-d öznitelik matrisi
        labels.npy    <- karşılık gelen etiket dizisi (string veya int)
====================================================================
"""

import os
import warnings
import numpy as np
import librosa
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import xgboost as xgb
import optuna
from optuna.samplers import TPESampler

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ─────────────────────────────────────────────
# 0. GLOBAL AYARLAR
# ─────────────────────────────────────────────
SAMPLE_RATE   = 22050   # Librosa varsayılanı
DURATION      = 3       # Saniye — kırp veya pad
N_MFCC        = 40
N_FOLDS       = 5
RANDOM_STATE  = 42
N_OPTUNA_TRIALS = 50    # İstersen artırabilirsin
PCA_VARIANCE  = 0.95    # Toplam varyansın %95'ini tutan bileşen sayısı

# ─────────────────────────────────────────────
# 1. VERİ ARTIRMA (DATA AUGMENTATION)
# ─────────────────────────────────────────────

def add_white_noise(signal: np.ndarray, noise_factor: float = 0.005) -> np.ndarray:
    """Sinyalin üstüne Gaussian beyaz gürültü ekler."""
    noise = np.random.normal(0, signal.std(), signal.size)
    return signal + noise_factor * noise


def time_stretch(signal: np.ndarray, rate: float = None) -> np.ndarray:
    """
    Ses sinyalini zaman ekseninde yavaşlatır veya hızlandırır.
    rate parametresi None olursa [0.8, 1.2] aralığında rastgele seçilir.
    """
    if rate is None:
        rate = np.random.uniform(0.8, 1.2)
    return librosa.effects.time_stretch(signal, rate=rate)


def pitch_shift(signal: np.ndarray, sr: int = SAMPLE_RATE,
                n_steps: float = None) -> np.ndarray:
    """
    Ses sinyalinin perdesini (pitch) kaydırır.
    n_steps None ise [-4, 4] yarım ton aralığında rastgele seçilir.
    """
    if n_steps is None:
        n_steps = np.random.uniform(-4, 4)
    return librosa.effects.pitch_shift(signal, sr=sr, n_steps=n_steps)


def augment_signal(signal: np.ndarray, sr: int = SAMPLE_RATE) -> list:
    """
    Bir ham sinyal için 3 artırılmış versiyon döndürür:
        [white_noise_eklendi, time_stretched, pitch_shifted]
    """
    augmented = []
    try:
        augmented.append(add_white_noise(signal))
    except Exception as e:
        print(f"  [!] White noise augmentation başarısız: {e}")

    try:
        augmented.append(time_stretch(signal))
    except Exception as e:
        print(f"  [!] Time stretch augmentation başarısız: {e}")

    try:
        augmented.append(pitch_shift(signal, sr=sr))
    except Exception as e:
        print(f"  [!] Pitch shift augmentation başarısız: {e}")

    return augmented


# ─────────────────────────────────────────────
# 2. ÖZNİTELİK ÇIKARIMI
# ─────────────────────────────────────────────

def extract_features(signal: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Bir ses sinyalinden 286 boyutlu öznitelik vektörü çıkarır.
    İçerik: MFCC (mean+std), Spectral Contrast, RMS, ZCR, Spectral Rolloff
    """
    # --- Uzunluğu sabit tut ---
    target_length = sr * DURATION
    if len(signal) < target_length:
        signal = np.pad(signal, (0, target_length - len(signal)))
    else:
        signal = signal[:target_length]

    features = []

    # MFCC — 40 katsayı × (mean + std) = 80 boyut
    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=N_MFCC)
    features.extend(np.mean(mfcc, axis=1))
    features.extend(np.std(mfcc, axis=1))

    # MFCC Delta — 40 × 2 = 80 boyut
    mfcc_delta = librosa.feature.delta(mfcc)
    features.extend(np.mean(mfcc_delta, axis=1))
    features.extend(np.std(mfcc_delta, axis=1))

    # Spectral Contrast — 7 bant × (mean + std) = 14 boyut
    contrast = librosa.feature.spectral_contrast(y=signal, sr=sr)
    features.extend(np.mean(contrast, axis=1))
    features.extend(np.std(contrast, axis=1))

    # Mel Spectrogram — 128 bant ortalaması = 128 boyut (isteğe göre kısalt)
    # Boyutu sabit tutmak için ilk 64 bantı al → 64 boyut
    mel = librosa.feature.melspectrogram(y=signal, sr=sr, n_mels=64)
    features.extend(np.mean(mel, axis=1))

    # Skaler öznitelikler — 4 boyut
    rms     = librosa.feature.rms(y=signal)
    zcr     = librosa.feature.zero_crossing_rate(y=signal)
    rolloff = librosa.feature.spectral_rolloff(y=signal, sr=sr)
    centroid = librosa.feature.spectral_centroid(y=signal, sr=sr)

    features.append(np.mean(rms))
    features.append(np.mean(zcr))
    features.append(np.mean(rolloff))
    features.append(np.mean(centroid))

    return np.array(features)


def load_and_augment_dataset(data_dir: str,
                              augment: bool = True) -> tuple:
    """
    data_dir altındaki WAV dosyalarını okur.
    Klasör yapısı: data_dir/<etiket>/<dosya>.wav
    Augmentation açıksa orijinal + 3 kopyayı işler.
    Döndürür: (X: np.ndarray, y: np.ndarray[str])
    """
    X, y = [], []
    label_dirs = sorted(os.listdir(data_dir))
    print(f"[+] {len(label_dirs)} sınıf bulundu: {label_dirs}\n")

    for label in label_dirs:
        label_path = os.path.join(data_dir, label)
        if not os.path.isdir(label_path):
            continue

        wav_files = [f for f in os.listdir(label_path) if f.endswith(".wav")]
        print(f"  {label}: {len(wav_files)} dosya işleniyor...")

        for wav_file in wav_files:
            filepath = os.path.join(label_path, wav_file)
            try:
                signal, sr = librosa.load(filepath, sr=SAMPLE_RATE)

                # Orijinal
                X.append(extract_features(signal, sr))
                y.append(label)

                # Artırılmış versiyonlar
                if augment:
                    for aug_signal in augment_signal(signal, sr):
                        X.append(extract_features(aug_signal, sr))
                        y.append(label)

            except Exception as e:
                print(f"    [!] {wav_file} okunamadı: {e}")

    return np.array(X), np.array(y)


# ─────────────────────────────────────────────
# 3. BOYUT AZALTMA / ÖZNİTELİK SEÇİMİ
# ─────────────────────────────────────────────

def build_reducer(method: str = "pca", n_components: int = None,
                  k_best: int = 100) -> object:
    """
    method='pca'  → PCA (toplam varyansın PCA_VARIANCE'ını tutan bileşen sayısı)
    method='kbest' → SelectKBest(f_classif, k=k_best)
    """
    if method == "pca":
        n = n_components if n_components else PCA_VARIANCE
        print(f"[+] PCA kullanılıyor (explained_variance={n})")
        return PCA(n_components=n, random_state=RANDOM_STATE)
    elif method == "kbest":
        print(f"[+] SelectKBest kullanılıyor (k={k_best})")
        return SelectKBest(score_func=f_classif, k=k_best)
    else:
        raise ValueError("method 'pca' veya 'kbest' olmalı.")


# ─────────────────────────────────────────────
# 4. OPTUNA HİPERPARAMETRE OPTİMİZASYONU
# ─────────────────────────────────────────────

def optimize_xgboost(X_train: np.ndarray, y_train: np.ndarray,
                     n_trials: int = N_OPTUNA_TRIALS) -> dict:
    """
    XGBoost için Optuna ile hiperparametre araması.
    StratifiedKFold CV skoru (ortalama) optimize edilir.
    """
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                          random_state=RANDOM_STATE)

    def objective(trial):
        params = {
            "n_estimators"     : trial.suggest_int("n_estimators", 100, 800),
            "max_depth"        : trial.suggest_int("max_depth", 3, 12),
            "learning_rate"    : trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "subsample"        : trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree" : trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight" : trial.suggest_int("min_child_weight", 1, 10),
            "gamma"            : trial.suggest_float("gamma", 0, 5),
            "reg_alpha"        : trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda"       : trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "use_label_encoder": False,
            "eval_metric"      : "mlogloss",
            "random_state"     : RANDOM_STATE,
            "n_jobs"           : -1,
        }
        model = xgb.XGBClassifier(**params)
        scores = cross_val_score(model, X_train, y_train,
                                 cv=skf, scoring="accuracy", n_jobs=-1)
        return scores.mean()

    study = optuna.create_study(direction="maximize",
                                sampler=TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\n[XGBoost] En iyi CV doğruluğu : {study.best_value:.4f}")
    print(f"[XGBoost] En iyi parametreler : {study.best_params}")
    return study.best_params


def optimize_svm(X_train: np.ndarray, y_train: np.ndarray,
                 n_trials: int = N_OPTUNA_TRIALS) -> dict:
    """
    SVM (RBF Kernel) için Optuna ile hiperparametre araması.
    """
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                          random_state=RANDOM_STATE)

    def objective(trial):
        C     = trial.suggest_float("C", 1e-2, 1e3, log=True)
        gamma = trial.suggest_float("gamma", 1e-4, 1e1, log=True)
        model = SVC(kernel="rbf", C=C, gamma=gamma,
                    decision_function_shape="ovr",
                    random_state=RANDOM_STATE)
        scores = cross_val_score(model, X_train, y_train,
                                 cv=skf, scoring="accuracy", n_jobs=-1)
        return scores.mean()

    study = optuna.create_study(direction="maximize",
                                sampler=TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\n[SVM] En iyi CV doğruluğu : {study.best_value:.4f}")
    print(f"[SVM] En iyi parametreler : {study.best_params}")
    return study.best_params


# ─────────────────────────────────────────────
# 5. CROSS-VALIDATION RAPORU
# ─────────────────────────────────────────────

def cross_validate_model(model, X: np.ndarray, y: np.ndarray,
                         model_name: str = "Model") -> None:
    """
    StratifiedKFold ile modeli değerlendirir; ortalama ve std raporlar.
    """
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                          random_state=RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=skf,
                             scoring="accuracy", n_jobs=-1)
    print(f"\n{'='*50}")
    print(f"[{model_name}] {N_FOLDS}-Fold Stratified CV Sonuçları")
    print(f"  Her fold doğruluğu : {np.round(scores, 4)}")
    print(f"  Ortalama           : {scores.mean():.4f}")
    print(f"  Std. sapma         : {scores.std():.4f}")
    print(f"{'='*50}\n")


# ─────────────────────────────────────────────
# 6. ANA PIPELINE
# ─────────────────────────────────────────────

def run_pipeline(data_dir: str = None,
                 features_path: str = None,
                 labels_path: str = None,
                 reducer_method: str = "pca",
                 augment: bool = True) -> None:
    """
    Tam Faz-2 pipeline'ı çalıştırır.

    Seçenek A: data_dir vererek ham WAV dosyalarından başla.
    Seçenek B: features_path + labels_path vererek önceden çıkarılmış
               özniteliklerden başla (augmentation atlanır).
    """

    # ── 6.1 Veri Yükleme ──────────────────────────────────────────
    if features_path and labels_path:
        print("[+] Önceden çıkarılmış öznitelikler yükleniyor...")
        X = np.load(features_path)
        y_raw = np.load(labels_path, allow_pickle=True)
        print(f"    X şekli: {X.shape}, y boyutu: {y_raw.shape}")
    elif data_dir:
        print("[+] Ham ses dosyalarından öznitelikler çıkarılıyor...")
        X, y_raw = load_and_augment_dataset(data_dir, augment=augment)
        print(f"\n    Augmentation sonrası X şekli: {X.shape}")
        # İleride tekrar kullanmak için kaydet
        np.save("features_augmented.npy", X)
        np.save("labels_augmented.npy",   y_raw)
        print("    [+] Öznitelikler 'features_augmented.npy' olarak kaydedildi.")
    else:
        raise ValueError("data_dir veya (features_path + labels_path) belirtilmeli.")

    # ── 6.2 Etiket Kodlama ────────────────────────────────────────
    le = LabelEncoder()
    y  = le.fit_transform(y_raw)
    n_classes = len(le.classes_)
    print(f"\n[+] Toplam sınıf sayısı: {n_classes}")
    print(f"    Sınıflar: {list(le.classes_)}\n")

    # ── 6.3 Ölçeklendirme ─────────────────────────────────────────
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ── 6.4 Boyut Azaltma ─────────────────────────────────────────
    reducer  = build_reducer(method=reducer_method)
    X_reduced = reducer.fit_transform(X_scaled, y)

    if reducer_method == "pca":
        print(f"    PCA sonrası boyut: {X_scaled.shape[1]} → {X_reduced.shape[1]}\n")
    else:
        print(f"    SelectKBest sonrası boyut: {X_scaled.shape[1]} → {X_reduced.shape[1]}\n")

    # ── 6.5 XGBoost Optimizasyonu ─────────────────────────────────
    print("=" * 50)
    print("XGBoost Hiperparametre Optimizasyonu Başlıyor...")
    print("=" * 50)
    best_xgb_params = optimize_xgboost(X_reduced, y)

    xgb_model = xgb.XGBClassifier(
        **best_xgb_params,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    cross_validate_model(xgb_model, X_reduced, y, model_name="XGBoost (Optimized)")

    # ── 6.6 SVM Optimizasyonu ─────────────────────────────────────
    print("=" * 50)
    print("SVM (RBF) Hiperparametre Optimizasyonu Başlıyor...")
    print("=" * 50)
    best_svm_params = optimize_svm(X_reduced, y)

    svm_model = SVC(
        kernel="rbf",
        **best_svm_params,
        decision_function_shape="ovr",
        random_state=RANDOM_STATE,
    )
    cross_validate_model(svm_model, X_reduced, y, model_name="SVM RBF (Optimized)")

    # ── 6.7 Son Değerlendirme (tam eğitim seti üzerinde) ──────────
    print("\n[+] Her iki model tüm veri üzerinde fit ediliyor (final rapor)...")
    from sklearn.model_selection import train_test_split

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_reduced, y, test_size=0.2, stratify=y,
        random_state=RANDOM_STATE
    )

    # XGBoost final
    xgb_model.fit(X_tr, y_tr)
    y_pred_xgb = xgb_model.predict(X_te)
    print("\n── XGBoost Final Test Raporu ──")
    print(classification_report(y_te, y_pred_xgb,
                                target_names=[str(c) for c in le.classes_]))

    # SVM final
    svm_model.fit(X_tr, y_tr)
    y_pred_svm = svm_model.predict(X_te)
    print("\n── SVM Final Test Raporu ──")
    print(classification_report(y_te, y_pred_svm,
                                target_names=[str(c) for c in le.classes_]))


# ─────────────────────────────────────────────
# 7. ÇALIŞTIR
# ─────────────────────────────────────────────

if __name__ == "__main__":
    run_pipeline(
        data_dir=r"C:\Users\ERCAN\Desktop\Midterm_Dataset_2026-20260327T092712Z-1-001\Midterm_Dataset_2026",
        reducer_method="pca",
        augment=True
    )