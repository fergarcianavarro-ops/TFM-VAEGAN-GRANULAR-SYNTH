"""
Importaciones comunes del proyecto.

Este módulo centraliza imports de uso transversal para que los archivos del
paquete se mantengan limpios. No contiene lógica de entrenamiento.
"""
from __future__ import annotations

import os
import json
import math
import random
from pathlib import Path
from collections import Counter
from datetime import datetime
from typing import Optional, Any, Dict, List, Tuple

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split

try:
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, Callback
    from pytorch_lightning.loggers import CSVLogger
except Exception:  # permite importar módulos de evaluación sin Lightning instalado
    pl = None
    ModelCheckpoint = EarlyStopping = Callback = CSVLogger = None

try:
    import soundfile as sf
except Exception:
    sf = None

try:
    import librosa
    import librosa.display
except Exception:
    librosa = None

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
except Exception:
    plt = None
    sns = None

try:
    from sklearn.decomposition import PCA
except Exception:
    PCA = None

try:
    from IPython.display import Audio, display
except Exception:
    Audio = None
    def display(*args, **kwargs):
        return None


DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
