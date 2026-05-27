import json
import math
from pathlib import Path

import gradio as gr
import torch
from safetensors.torch import load_file
from torch import nn
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DistilBertConfig,
    DistilBertModel,
    DistilBertPreTrainedModel,
)
from transformers.modeling_outputs import SequenceClassifierOutput

# ── Model classes (copied from project) ──────────────────────────────────────


class TabularBranch(nn.Module):
    def __init__(
        self, cat_vocab_sizes, num_numeric, embed_dim=8, output_dim=64, dropout=0.2
    ):
        super().__init__()
        self.embeddings = nn.ModuleDict(
            {
                col.replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
                .replace("/", "_"): nn.Embedding(vocab_size, embed_dim)
                for col, vocab_size in cat_vocab_sizes.items()
            }
        )
        total_cat_dim = len(cat_vocab_sizes) * embed_dim
        self.proj = nn.Sequential(
            nn.Linear(total_cat_dim + num_numeric, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, tabular_cat, tabular_num):
        embeds = [
            list(self.embeddings.values())[i](tabular_cat[:, i])
            for i in range(tabular_cat.size(1))
        ]
        return self.proj(torch.cat([torch.cat(embeds, dim=-1), tabular_num], dim=-1))


class MultimodalDistilBertClassifier(DistilBertPreTrainedModel):
    config_class = DistilBertConfig

    def __init__(self, config, cat_vocab_sizes, num_numeric=6, embed_dim=8):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.distilbert = DistilBertModel(config)
        self.text_proj = nn.Sequential(
            nn.Linear(config.dim, 256),
            nn.ReLU(),
            nn.Dropout(getattr(config, "seq_classif_dropout", 0.3)),
        )
        self.tabular_branch = TabularBranch(cat_vocab_sizes, num_numeric, embed_dim)
        self.fusion_norm = nn.LayerNorm(320)
        self.classifier = nn.Sequential(
            nn.Linear(320, 128),
            nn.ReLU(),
            nn.Dropout(getattr(config, "seq_classif_dropout", 0.3)),
            nn.Linear(128, config.num_labels),
        )
        self.post_init()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        tabular_cat=None,
        tabular_num=None,
        labels=None,
        **kwargs,
    ):
        out = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        text_vec = self.text_proj(out.last_hidden_state[:, 0])
        tab_vec = self.tabular_branch(tabular_cat, tabular_num)
        logits = self.classifier(
            self.fusion_norm(torch.cat([text_vec, tab_vec], dim=-1))
        )
        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(
                logits.view(-1, self.num_labels), labels.view(-1)
            )
        return SequenceClassifierOutput(loss=loss, logits=logits)


# ── Load models ───────────────────────────────────────────────────────────────

LABELS = {0: "Fast", 1: "Medium", 2: "Slow", 3: "Unresolved"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MM_DIR = Path("multimodal_model")

# Text-only model (custom class on Hub — requires trust_remote_code)
text_tokenizer = AutoTokenizer.from_pretrained("Mohamedhiba/resolvenyc")
text_model = AutoModelForSequenceClassification.from_pretrained(
    "Mohamedhiba/resolvenyc", trust_remote_code=True
)
text_model.eval().to(DEVICE)

# Multimodal model (from local files)
with open(MM_DIR / "multimodal_config.json") as f:
    mm_cfg = json.load(f)
with open(MM_DIR / "categorical_vocabs.json") as f:
    cat_vocabs = json.load(f)

mm_config = DistilBertConfig.from_pretrained(MM_DIR, num_labels=4)
mm_model = MultimodalDistilBertClassifier(
    mm_config,
    cat_vocab_sizes=mm_cfg["cat_vocab_sizes"],
    num_numeric=mm_cfg["num_numeric"],
    embed_dim=mm_cfg["embed_dim"],
)
state = load_file(MM_DIR / "model.safetensors", device=DEVICE)
mm_model.load_state_dict(state)
mm_model.eval().to(DEVICE)

mm_tokenizer = AutoTokenizer.from_pretrained(MM_DIR)

CAT_COLS = mm_cfg["categorical_cols"]

# ── Inference helpers ─────────────────────────────────────────────────────────


def sincos(val, period):
    rad = 2 * math.pi * val / period
    return math.sin(rad), math.cos(rad)


def predict_text(text):
    if not text.strip():
        return {}, "Please enter a complaint description."
    enc = text_tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(
        DEVICE
    )
    with torch.no_grad():
        logits = text_model(**enc).logits
    probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
    pred = int(torch.argmax(logits))
    return {
        LABELS[i]: round(probs[i], 4) for i in range(4)
    }, f"**Predicted: {LABELS[pred]}**"


def predict_multimodal(
    text, agency, complaint_type, location_type, borough, channel, hour, dow, month
):
    if not text.strip():
        return {}, "Please enter a complaint description."

    enc = mm_tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(
        DEVICE
    )

    cat_indices = []
    for col, val in zip(
        CAT_COLS, [agency, complaint_type, location_type, borough, channel]
    ):
        cat_indices.append(cat_vocabs[col].get(val, 0))
    tabular_cat = torch.tensor([cat_indices], dtype=torch.long).to(DEVICE)

    hs, hc = sincos(hour, 24)
    ds, dc = sincos(dow, 7)
    ms, mc = sincos(month, 12)
    tabular_num = torch.tensor([[hs, hc, ds, dc, ms, mc]], dtype=torch.float).to(DEVICE)

    with torch.no_grad():
        logits = mm_model(
            **enc, tabular_cat=tabular_cat, tabular_num=tabular_num
        ).logits
    probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
    pred = int(torch.argmax(logits))
    return {
        LABELS[i]: round(probs[i], 4) for i in range(4)
    }, f"**Predicted: {LABELS[pred]}**"


# ── Gradio UI ─────────────────────────────────────────────────────────────────

AGENCY_CHOICES = list(cat_vocabs["Agency"].keys())[1:]
PROBLEM_CHOICES = list(cat_vocabs["Problem (formerly Complaint Type)"].keys())[1:]
LOCATION_CHOICES = list(cat_vocabs["Location Type"].keys())[1:]
BOROUGH_CHOICES = list(cat_vocabs["Borough"].keys())[1:]
CHANNEL_CHOICES = list(cat_vocabs["Open Data Channel Type"].keys())[1:]
DOW_LABELS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

with gr.Blocks(title="ResolveNYC — Resolution Time Predictor") as demo:
    gr.Markdown(
        """
# ResolveNYC — Resolution Time Predictor
Predicts how long a NYC 311 service request will take to resolve.
**Classes:** Fast (≤4h) · Medium (4–58h) · Slow (≥58h) · Unresolved
"""
    )

    with gr.Tabs():
        # ── Tab 1: Text-only ──────────────────────────────────────────────────
        with gr.Tab("Text-only DistilBERT (5.3)"):
            gr.Markdown(
                "Uses only the complaint description text. Model: `Mohamedhiba/resolvenyc`"
            )
            t_text = gr.Textbox(
                label="Complaint Description",
                lines=3,
                placeholder="e.g. Heat not working in my apartment",
            )
            t_btn = gr.Button("Predict", variant="primary")
            t_label = gr.Markdown()
            t_probs = gr.Label(label="Class Probabilities")
            t_btn.click(predict_text, inputs=t_text, outputs=[t_probs, t_label])

        # ── Tab 2: Multimodal ─────────────────────────────────────────────────
        with gr.Tab("Multimodal Full Fine-tune (5.4)"):
            gr.Markdown(
                "Uses complaint text **+** Agency, Borough, Type, and time. Best model: 78% accuracy, 3-class F1 = 0.75"
            )
            with gr.Row():
                m_text = gr.Textbox(
                    label="Complaint Description",
                    lines=3,
                    placeholder="e.g. Heat not working in my apartment",
                )
            with gr.Row():
                m_agency = gr.Dropdown(AGENCY_CHOICES, label="Agency", value="HPD")
                m_problem = gr.Dropdown(
                    PROBLEM_CHOICES, label="Complaint Type", value="HEAT/HOT WATER"
                )
                m_location = gr.Dropdown(
                    LOCATION_CHOICES,
                    label="Location Type",
                    value="RESIDENTIAL BUILDING",
                )
            with gr.Row():
                m_borough = gr.Dropdown(BOROUGH_CHOICES, label="Borough", value="BRONX")
                m_channel = gr.Dropdown(CHANNEL_CHOICES, label="Channel", value="PHONE")
            with gr.Row():
                m_hour = gr.Slider(0, 23, value=10, step=1, label="Hour of day (0–23)")
                m_dow = gr.Slider(
                    0, 6, value=1, step=1, label="Day of week (0=Mon, 6=Sun)"
                )
                m_month = gr.Slider(1, 12, value=1, step=1, label="Month (1–12)")
            m_btn = gr.Button("Predict", variant="primary")
            m_label = gr.Markdown()
            m_probs = gr.Label(label="Class Probabilities")
            m_btn.click(
                predict_multimodal,
                inputs=[
                    m_text,
                    m_agency,
                    m_problem,
                    m_location,
                    m_borough,
                    m_channel,
                    m_hour,
                    m_dow,
                    m_month,
                ],
                outputs=[m_probs, m_label],
            )

demo.launch()
