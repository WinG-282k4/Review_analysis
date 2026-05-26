"""
AI Service — PhoBERT Multi-Task ABSA
=====================================
Kiến trúc: vinai/phobert-base-v2 + 3 classification heads (quality, package, shipping)
Tiền xử lý: Unicode → lowercase → teencode → ViTokenizer → clean → stopwords
Nhãn (PyTorch internal): 0=Không nhắc tới, 1=Tiêu cực, 2=Bình thường, 3=Tích cực
Nhãn trả về app (khớp 0006_labeled.csv): -1=Không đề cập, 0=Tiêu cực, 1=Trung bình, 2=Tích cực
"""

import os
import unicodedata
import regex as re
import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)

# ── Đường dẫn ──────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
APP_DIR      = os.path.dirname(BASE_DIR)
MODEL_DIR    = os.path.join(APP_DIR, 'Model')
WEIGHT_PATH  = os.path.join(MODEL_DIR, 'phobert_absa_v1.pth')
STOPWORD_FILE = os.path.join(MODEL_DIR, 'vietnamese-stopwords-dash.txt')
TEENCODE_FILE = os.path.join(MODEL_DIR, 'teencode.txt')

PHOBERT_NAME = "vinai/phobert-base-v2"
MAX_LEN      = 256

# ── Ánh xạ nhãn PyTorch → nhãn app ────────────────────────────────────────
# Khi train: nhãn gốc [-1,0,1,2] được shift +1 → [0,1,2,3]
# Khi infer:  argmax → [0,1,2,3] → shift -1 → [-1,0,1,2] (app format)
TORCH_TO_APP = {0: -1, 1: 0, 2: 1, 3: 2}

# ── Singleton state ────────────────────────────────────────────────────────
_model     = None
_tokenizer = None
_stopwords = set()
_teencode  = {}
_initialized = False


# ══════════════════════════════════════════════════════════════════════════════
# 1. KIẾN TRÚC MODEL (y hệt notebook Cell 9)
# ══════════════════════════════════════════════════════════════════════════════
class MultiTaskPhoBERT(nn.Module):
    def __init__(self, model_name: str, num_classes: int = 4):
        super().__init__()
        from transformers import AutoModel
        self.bert = AutoModel.from_pretrained(model_name)
        self.drop = nn.Dropout(p=0.3)
        hidden_size = self.bert.config.hidden_size

        self.quality_head  = nn.Linear(hidden_size, num_classes)
        self.package_head  = nn.Linear(hidden_size, num_classes)
        self.shipping_head = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled  = outputs.pooler_output
        if pooled is None:
            pooled = outputs.last_hidden_state[:, 0, :]
        dropped = self.drop(pooled)
        return (
            self.quality_head(dropped),
            self.package_head(dropped),
            self.shipping_head(dropped),
        )


# ══════════════════════════════════════════════════════════════════════════════
# 2. TIỀN XỬ LÝ (y hệt notebook Cell 4 & 5)
# ══════════════════════════════════════════════════════════════════════════════
def _load_resources():
    global _stopwords, _teencode

    # Stopwords
    if os.path.exists(STOPWORD_FILE):
        with open(STOPWORD_FILE, 'r', encoding='utf-8') as f:
            _stopwords = set(line.strip() for line in f if line.strip())
        logger.info(f"Loaded {len(_stopwords)} stopwords")
    else:
        logger.warning(f"Stopword file not found: {STOPWORD_FILE}")

    # Teencode dictionary
    if os.path.exists(TEENCODE_FILE):
        with open(TEENCODE_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    _teencode[parts[0].strip()] = parts[1].strip()
        logger.info(f"Loaded {len(_teencode)} teencode entries")
    else:
        logger.warning(f"Teencode file not found: {TEENCODE_FILE}")


def _chuan_hoa_unicode(text: str) -> str:
    return unicodedata.normalize('NFC', str(text))


def _map_teencode(sentence: str) -> str:
    if not _teencode:
        return sentence
    words = str(sentence).split()
    mapped = []
    for word in words:
        cw = re.sub(r'(^\p{P}*)([\p{L}.]*\p{L}+)(\p{P}*$)', r'\1/\2/\3', word).split('/')
        if len(cw) == 3 and cw[1]:
            cw[1] = _teencode.get(cw[1], cw[1])
            mapped.append(''.join(cw))
        else:
            mapped.append(word)
    return ' '.join(mapped)


def _preprocess(text: str) -> str:
    """Pipeline tiền xử lý y hệt notebook."""
    from pyvi import ViTokenizer

    text = _chuan_hoa_unicode(text).lower()
    text = _map_teencode(text)
    text = ViTokenizer.tokenize(text)

    # Làm sạch ký tự đặc biệt (giữ lại tiếng Việt + underscore của ViTokenizer)
    text = re.sub(
        r'[^\s\wáàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệóòỏõọôốồổỗộơớờởỡợíìỉĩịúùủũụưứừửữựýỳỷỹỵđ_]',
        ' ', text
    )
    text = re.sub(r'\s+', ' ', text).strip()

    # Loại stopwords
    if _stopwords:
        text = ' '.join(w for w in text.split() if w not in _stopwords)

    return text


# ══════════════════════════════════════════════════════════════════════════════
# 3. LOAD MODEL
# ══════════════════════════════════════════════════════════════════════════════
def _initialize():
    global _model, _tokenizer, _initialized

    if _initialized:
        return

    if not os.path.exists(WEIGHT_PATH):
        raise FileNotFoundError(
            f"Không tìm thấy file trọng số: {WEIGHT_PATH}\n"
            f"Hãy đặt file phobert_absa_v1.pth vào thư mục Model/"
        )

    logger.info("Loading PhoBERT tokenizer...")
    from transformers import AutoTokenizer
    _tokenizer = AutoTokenizer.from_pretrained(PHOBERT_NAME)

    logger.info("Building model architecture...")
    device = torch.device('cpu')   # dùng CPU cho server
    _model = MultiTaskPhoBERT(PHOBERT_NAME, num_classes=4)

    logger.info(f"Loading weights from {WEIGHT_PATH} ...")
    state_dict = torch.load(WEIGHT_PATH, map_location=device, weights_only=True)
    _model.load_state_dict(state_dict)
    _model.to(device)
    _model.eval()

    _load_resources()
    _initialized = True
    logger.info("✅ PhoBERT ABSA model loaded successfully!")


# ══════════════════════════════════════════════════════════════════════════════
# 4. INFERENCE (y hệt notebook Cell 13 — predict_sample)
# ══════════════════════════════════════════════════════════════════════════════
def predict_labels(text: str) -> dict:
    """
    Nhận vào một đoạn text review tiếng Việt.

    Returns:
        dict với keys: quality, package, shipping
        Values: 2 (tích cực), 1 (trung bình), 0 (tiêu cực), -1 (không đề cập)
    """
    _initialize()

    device = next(_model.parameters()).device

    # Tiền xử lý
    processed = _preprocess(text)

    # Tokenize
    encoding = _tokenizer(
        processed,
        truncation=True,
        padding='max_length',
        max_length=MAX_LEN,
        return_tensors='pt',
    )
    input_ids      = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    # Inference
    with torch.no_grad():
        q_logits, p_logits, s_logits = _model(input_ids, attention_mask)

    # argmax → shift sang app format
    q = TORCH_TO_APP[torch.argmax(q_logits).item()]
    p = TORCH_TO_APP[torch.argmax(p_logits).item()]
    s = TORCH_TO_APP[torch.argmax(s_logits).item()]

    return {'quality': q, 'package': p, 'shipping': s}
