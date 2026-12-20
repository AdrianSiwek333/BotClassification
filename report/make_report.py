"""Generuje raport PDF (max 6 stron) na podstawie analizy z analysis.ipynb.

Skrypt uruchamia komórki kodu z notatnika (te same kroki przygotowania danych,
selekcji cech i trenowania modeli), a następnie na podstawie otrzymanych
obiektów tworzy wykresy i składa raport `report/raport.pdf`.

Uruchomienie (z katalogu głównego projektu):
    uv run python report/make_report.py
"""

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sklearn.metrics import confusion_matrix, roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "report"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

USER_COLOR = "#2f6db3"
BOT_COLOR = "#e07b2a"
NEW_COLOR = "#2a9d6f"
MODEL_COLORS = {
    "Las Losowy": "#2f6db3",
    "Gradient Boosting": "#e07b2a",
    "Regresja Logistyczna": "#7a5cb8",
}


# ---------------------------------------------------------------------------
# 1. Uruchomienie kodu z notatnika
# ---------------------------------------------------------------------------
def run_notebook(path):
    """Wykonuje komórki kodu notatnika i zwraca przestrzeń nazw z wynikami."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    namespace = {"__name__": "__notebook__"}
    original_show = plt.show
    plt.show = lambda *a, **k: plt.close("all")
    try:
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                exec("".join(cell["source"]), namespace)
                plt.close("all")
    finally:
        plt.show = original_show
    return namespace


os.chdir(ROOT)
ns = run_notebook(ROOT / "analysis.ipynb")

df = ns["df"]
raw = pd.read_csv(ROOT / "bots_vs_users.csv")
new_features = ns["new_features"]
bins = ns["bins"]
num_to_drop = ns["num_to_drop"]
cat_to_drop = ns["cat_to_drop"]
selected_columns = list(ns["selected_columns"])
mi_sorted = ns["mi_sorted"]
scs = ns["scs"]
evaluate_model = ns["evaluate_model"]
X_train, X_val = ns["X_train"], ns["X_val"]
y_train, y_val = ns["y_train"], ns["y_val"]
cv_scores = ns["cv_scores"]
base_models = ns["base_models"]

# Podstawowe liczby o zbiorze
n_obs = len(df)
n_raw_attrs = raw.shape[1] - 1
ACTIVITY_COLS = ["posts_count", "avg_likes", "links_ratio", "hashtags_ratio", "avg_keywords",
                 "avg_text_length", "attachments_ratio", "avg_comments", "reposts_ratio", "ads_ratio",
                 "avg_views", "posting_frequency_days", "phone_numbers_ratio", "avg_text_uniqueness"]
num_continuous = ACTIVITY_COLS + ["subscribers_count"]
class_counts = df["target"].value_counts()

# Wyniki modeli
train_scores = {m: evaluate_model(mod, X_train, y_train) for m, mod in base_models.items()}
valid_scores = {m: evaluate_model(mod, X_val, y_val) for m, mod in base_models.items()}
best_model = max(valid_scores, key=lambda m: valid_scores[m]["F1 score"])
cms = {m: confusion_matrix(y_val, mod.predict(X_val)) for m, mod in base_models.items()}

# Statystyki opisujące zbiór danych
raw_x_num = raw.drop(columns="target").replace("Unknown", np.nan).apply(pd.to_numeric, errors="coerce")
missing_mask = raw.drop(columns="target").isna() | (raw.drop(columns="target") == "Unknown")
missing_total = missing_mask.values.mean()
missing_by_class = missing_mask.mean(axis=1).groupby(raw.target).mean()
no_posts = raw_x_num["posts_count"].isna().groupby(raw.target).mean()
no_subs = raw_x_num["subscribers_count"].isna().groupby(raw.target).mean()
subs_median = raw_x_num["subscribers_count"].groupby(raw.target).median()
rate = {c: (raw_x_num[c] == 1).groupby(raw.target).mean()
        for c in ["has_photo", "has_mobile", "can_add_as_friend", "is_profile_closed", "audio_available"]}
dup_rows = raw.duplicated()
dup_by_class = raw.loc[dup_rows, "target"].value_counts()
profile_key = raw.drop(columns="target").fillna("NA").astype(str).apply(tuple, axis=1)
profile_groups = raw.groupby(profile_key)["target"].agg(["count", "sum", "nunique"])
top_profile = profile_groups.sort_values("count", ascending=False).iloc[0]
conflicts = profile_groups[profile_groups["nunique"] > 1]
conflict_rows = int(conflicts["count"].sum())
min_errors = int(np.minimum(conflicts["sum"], conflicts["count"] - conflicts["sum"]).sum())
skew_vals = df[["avg_views", "avg_likes", "subscribers_count"]].skew()


def pct(x, d=0):
    return f"{x * 100:.{d}f}%".replace(".", ",")


# Analiza błędów najlepszego modelu na zbiorze walidacyjnym
val_info = df.loc[y_val.index, ["profile_completeness", "target"]].copy()
val_info["pred"] = base_models[best_model].predict(X_val)
err_pc = {
    "bot_ok": val_info.query("target == 1 and pred == 1").profile_completeness.mean(),
    "bot_missed": val_info.query("target == 1 and pred == 0").profile_completeness.mean(),
    "user_ok": val_info.query("target == 0 and pred == 0").profile_completeness.mean(),
    "user_false": val_info.query("target == 0 and pred == 1").profile_completeness.mean(),
}

# Duplikaty między zbiorem uczącym i walidacyjnym (spostrzeżenie o danych)
raw_x = raw.drop(columns="target").fillna("NA").astype(str)
train_keys = set(map(tuple, raw_x.loc[y_train.index].values))
dup_share = np.mean([tuple(r) in train_keys for r in raw_x.loc[y_val.index].values])


# ---------------------------------------------------------------------------
# 2. Wykresy
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
})


def save(fig, name):
    path = FIG_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


# Wykres 2: informacja wzajemna (top 20), nowe cechy wyróżnione
top_mi = mi_sorted.head(20)[::-1]
fig, ax = plt.subplots(figsize=(10, 4.2))
bar_colors = [NEW_COLOR if c in new_features else ("#5a7fa8" if c in selected_columns else "#b8c4d0")
              for c in top_mi.index]
ax.barh(top_mi.index, top_mi.values, color=bar_colors)
ax.set_xlabel("Informacja wzajemna z klasą (zbiór uczący)")
ax.set_title("Ranking cech wg informacji wzajemnej (top 20)")
from matplotlib.patches import Patch  # noqa: E402

ax.legend(handles=[Patch(color=NEW_COLOR, label="nowa cecha"),
                   Patch(color="#5a7fa8", label="cecha bazowa wybrana (top 15)"),
                   Patch(color="#b8c4d0", label="cecha bazowa niewybrana")],
          frameon=False, loc="lower right")
fig.tight_layout()
fig_mi = save(fig, "rys1_informacja_wzajemna.png")

# Wykres 3: krzywe ROC + rozkład prawdopodobieństw najlepszego modelu (zbiór walidacyjny)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5), gridspec_kw={"width_ratios": [1.1, 1]})
for name, model in base_models.items():
    fpr, tpr, _ = roc_curve(y_val, model.predict_proba(X_val)[:, 1])
    ax1.plot(fpr, tpr, color=MODEL_COLORS[name], lw=1.8,
             label=f"{name} (AUC = {valid_scores[name]['AUC']:.3f})")
ax1.plot([0, 1], [0, 1], "--", color="#999999", lw=1)
ax1.set_xlabel("1 - specyficzność (FPR)")
ax1.set_ylabel("Czułość (TPR)")
ax1.set_title("Krzywe ROC - zbiór walidacyjny")
ax1.legend(frameon=False, loc="lower right", fontsize=8)

proba_best = base_models[best_model].predict_proba(X_val)[:, 1]
edges = np.linspace(0, 1, 26)
ax2.hist(proba_best[y_val.values == 0], bins=edges, color=USER_COLOR, alpha=0.65, label="Użytkownicy")
ax2.hist(proba_best[y_val.values == 1], bins=edges, color=BOT_COLOR, alpha=0.65, label="Boty")
ax2.axvline(0.5, color="#444444", ls="--", lw=1)
ax2.text(0.52, ax2.get_ylim()[1] * 0.25, "próg 0,5", fontsize=8, color="#444444")
ax2.set_xlabel("Prawdopodobieństwo klasy „bot”")
ax2.set_ylabel("Liczba kont")
ax2.set_title(f"Rozkład predykcji - {best_model}")
ax2.legend(frameon=False, loc="center", bbox_to_anchor=(0.5, 0.6))
fig.tight_layout()
fig_roc = save(fig, "rys4_roc_predykcje.png")
confident = np.mean((proba_best < 0.1) | (proba_best > 0.9))

# Wykres 5: macierze pomyłek wszystkich modeli
fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
labels = ["Użytkownik", "Bot"]
for ax, (name, cm_) in zip(axes, cms.items()):
    ax.imshow(cm_, cmap="Blues", vmin=0, vmax=cm_.max())
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm_[i, j]}", ha="center", va="center", fontsize=12,
                    color="white" if cm_[i, j] > cm_.max() / 2 else "black")
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predykcja")
    ax.set_title(f"{name}\n(błędy: {cm_[0, 1] + cm_[1, 0]})", fontsize=9.5)
    ax.spines[:].set_visible(False)
axes[0].set_ylabel("Klasa rzeczywista")
fig.tight_layout()
fig_cms = save(fig, "rys5_macierze_pomylek.png")

# Wykres 7: zbiór uczący vs walidacyjny dla każdego modelu
metric_names = ["Trafność", "Czułość", "Specyficzność", "Precyzja", "F1 score", "AUC"]
short = ["Traf.", "Czuł.", "Spec.", "Prec.", "F1", "AUC"]
fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True)
xm = np.arange(len(metric_names))
for ax, name in zip(axes, base_models):
    tr = [train_scores[name][m] for m in metric_names]
    va = [valid_scores[name][m] for m in metric_names]
    ax.bar(xm - 0.2, tr, 0.4, color=MODEL_COLORS[name], alpha=0.4, label="uczący")
    ax.bar(xm + 0.2, va, 0.4, color=MODEL_COLORS[name], label="walidacyjny")
    ax.set_xticks(xm, short, fontsize=8)
    ax.set_ylim(0.9, 1.0)
    ax.set_title(name)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
axes[0].set_ylabel("Wartość")
fig.tight_layout()
fig_trval = save(fig, "rys3_uczacy_walidacyjny.png")

# Wykres 8: walidacja krzyżowa - trafność w poszczególnych podzbiorach
fig, ax = plt.subplots(figsize=(10, 2.3))
for k, name in enumerate(base_models):
    folds = cv_scores[name]
    ax.scatter(folds, [k] * len(folds), color=MODEL_COLORS[name], s=40, alpha=0.7,
               label="podzbiory CV (zb. uczący)" if k == 0 else None)
    ax.scatter([valid_scores[name]["Trafność"]], [k], marker="D", s=60, color="black",
               label="zbiór walidacyjny" if k == 0 else None, zorder=3)
ax.set_yticks(range(len(base_models)), list(base_models))
ax.invert_yaxis()
ax.set_xlabel("Trafność")
ax.set_title("Walidacja krzyżowa (5 podzbiorów) a wynik na zbiorze walidacyjnym")
ax.grid(axis="x", alpha=0.3)
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig_cv = save(fig, "rys2_walidacja_krzyzowa.png")
cv_best_every_fold = all(
    all(cv_scores[best_model][i] >= cv_scores[m][i] for i in range(len(cv_scores[m]))) for m in base_models)
val_in_cv_range = all(cv_scores[m].min() <= valid_scores[m]["Trafność"] <= cv_scores[m].max() for m in base_models)

# Wykres 4: ważność cech (top 8) dla każdego modelu
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
for ax, (name, model) in zip(axes, base_models.items()):
    if hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=selected_columns)
        xlabel = "ważność (redukcja nieczystości)"
    else:
        imp = pd.Series(np.abs(model.coef_[0]), index=selected_columns)
        xlabel = "|współczynnik|"
    imp = imp.sort_values().tail(8)
    ax.barh(imp.index, imp.values,
            color=[NEW_COLOR if c in new_features else MODEL_COLORS[name] for c in imp.index])
    ax.set_title(name)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.tick_params(axis="y", labelsize=8)
fig.tight_layout()
fig_imp = save(fig, "rys6_waznosc_cech.png")




# ---------------------------------------------------------------------------
# 3. Raport PDF
# ---------------------------------------------------------------------------
pdfmetrics.registerFont(TTFont("Arial", "C:/Windows/Fonts/arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Bold", "C:/Windows/Fonts/arialbd.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Italic", "C:/Windows/Fonts/ariali.ttf"))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold", italic="Arial-Italic")

INK = colors.HexColor("#1f2933")
ACCENT = colors.HexColor("#24476b")
MUTED = colors.HexColor("#5f6b76")

body = ParagraphStyle("body", fontName="Arial", fontSize=9.2, leading=12.4, textColor=INK,
                      spaceAfter=4)
small = ParagraphStyle("small", parent=body, fontSize=8, leading=10, textColor=MUTED)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=11, bulletIndent=2, spaceAfter=2)
h1 = ParagraphStyle("h1", fontName="Arial-Bold", fontSize=12.5, leading=16, textColor=ACCENT,
                    spaceBefore=6, spaceAfter=4)
title = ParagraphStyle("title", fontName="Arial-Bold", fontSize=19, leading=23, textColor=ACCENT,
                       alignment=TA_CENTER, spaceAfter=2)
subtitle = ParagraphStyle("subtitle", parent=body, alignment=TA_CENTER, textColor=MUTED,
                          fontSize=9.5)
cell = ParagraphStyle("cell", parent=body, fontSize=8, leading=9.8, spaceAfter=0)
cell_b = ParagraphStyle("cell_b", parent=cell, fontName="Arial-Bold")
cell_h = ParagraphStyle("cell_h", parent=cell, fontName="Arial-Bold", textColor=colors.white)

PAGE_W = A4[0] - 3.2 * cm


def P(text, style=body):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(t, bullet, bulletText="•") for t in items]


def fmt(x, d=3):
    return f"{round(x, d) + 0.0:.{d}f}".replace(".", ",")


def table(rows, widths, bold_rows=(), align_right_from=None, zebra=True):
    data = [[P(c, cell_h) for c in rows[0]]]
    for i, r in enumerate(rows[1:], start=1):
        st = cell_b if i in bold_rows else cell
        data.append([P(str(c), st) for c in r])
    t = Table(data, colWidths=widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, ACCENT),
    ]
    if zebra:
        for i in range(1, len(data)):
            if i % 2 == 0:
                style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#eef2f6")))
    t.setStyle(TableStyle(style))
    return t


def figure(path, width=PAGE_W, caption=None):
    from PIL import Image as PILImage

    w, h = PILImage.open(path).size
    items = [Image(str(path), width=width, height=width * h / w)]
    if caption:
        items.append(P(caption, small))
    return KeepTogether(items)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Arial", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(1.6 * cm, 1.0 * cm, "Metody Data Mining - klasyfikacja użytkowników i botów")
    canvas.drawRightString(A4[0] - 1.6 * cm, 1.0 * cm, f"{doc.page}")
    canvas.restoreState()


story = []

# --- Strona 1: cel, zbiór danych, przygotowanie ----------------------------
story += [
    P("Klasyfikacja kont: użytkownicy vs boty", title),
    P("Projekt z przedmiotu Metody Data Mining · Adrian Siwek (223296), Mateusz Pszczółkowski (223315), "
      "Kamil Pracki (223510)", subtitle),
    Spacer(1, 8),
    P("1. Cel i zbiór danych", h1),
    P("Celem projektu jest zbudowanie modelu <b>klasyfikacji binarnej</b>, który na podstawie publicznie "
      "widocznych danych profilu odróżnia konta prawdziwych użytkowników portalu vk.com (<i>target</i> = 0) "
      "od botów (<i>target</i> = 1). Wykorzystano zbiór <i>Users vs Bots Classification</i> z serwisu "
      "Kaggle (juice0lover). Klasy są idealnie zbalansowane, więc trafność nie jest zawyżana przez "
      "dominującą klasę."),
    Spacer(1, 2),
    table([
        ["Właściwość", "Opis"],
        ["Źródło", "Kaggle - <i>Users vs Bots Classification</i>; publicznie widoczne profile portalu vk.com"],
        ["Liczba obserwacji", f"{n_obs} kont: {class_counts[0]} użytkowników i {class_counts[1]} botów (klasy zbalansowane 50 / 50)"],
        ["Zmienna celu", "<i>target</i>: 0 - konto prawdziwego użytkownika, 1 - bot"],
        ["Atrybuty bazowe", f"{n_raw_attrs}: {len(num_continuous)} ciągłych numerycznych oraz "
                            f"{n_raw_attrs - len(num_continuous)} binarnych / kategorycznych"],
        ["Grupy atrybutów", f"{sum(c.startswith('has_') for c in raw.columns)} × <i>has_*</i> (uzupełnione pola profilu), "
                            f"{sum(c.startswith('is_') for c in raw.columns)} × <i>is_*</i> (status profilu), "
                            f"{sum(c.startswith('can_') for c in raw.columns)} × <i>can_*</i> (możliwe interakcje), "
                            f"{len(ACTIVITY_COLS)} × aktywność postów, "
                            f"{n_raw_attrs - sum(c.startswith(('has_', 'is_', 'can_')) for c in raw.columns) - len(ACTIVITY_COLS)} pozostałych"],
        ["Nowe cechy", f"{len(new_features)} skonstruowanych na potrzeby projektu (sekcja 3)"],
        ["Braki danych", f"{pct(missing_total)} wszystkich wartości to <i>null</i> lub „Unknown”"],
        ["Duplikaty", f"{pct(dup_rows.mean(), 1)} wierszy to dokładne kopie innych rekordów"],
        ["Podział", f"70% zbiór uczący ({len(y_train)} kont), 30% zbiór walidacyjny ({len(y_val)} kont)"],
    ], [3.6 * cm, PAGE_W - 3.6 * cm]),
    Spacer(1, 6),
    P("<b>Atrybuty.</b> Zmienne <i>has_*</i> (np. has_photo, has_mobile, has_nickname) informują, czy dane pole "
      "profilu zostało uzupełnione; <i>is_*</i> opisują status profilu (zamknięty, zweryfikowany, zablokowany), "
      "a <i>can_*</i> - możliwe interakcje z kontem (wiadomość, dodanie do znajomych, zaproszenie do grupy). "
      "Zmienne ciągłe opisują aktywność: liczbę postów, średnie polubienia, komentarze i wyświetlenia, "
      "częstotliwość publikacji oraz udział linków, hashtagów, reklam czy repostów w postach. Pozostałe atrybuty "
      "to m.in. liczba subskrybentów, miasto, płeć, stan cywilny i dostępność audio."),
    P("<b>Braki danych</b> wynikają z tego, że dane pochodzą wyłącznie z publicznie widocznej części "
      "profilu. Braki rozkładają się bardzo nierówno: u botów "
      f"brakuje średnio {pct(missing_by_class[1])} pól, u użytkowników {pct(missing_by_class[0])}. "
      f"{pct(no_posts[1])} botów i {pct(no_posts[0])} użytkowników nie ma żadnych danych o postach, a liczba "
      f"subskrybentów jest nieznana dla {pct(no_subs[1])} botów wobec {pct(no_subs[0])} użytkowników. "
      "Sam brak informacji jest więc silnym sygnałem klasy."),
    P("<b>Różnice między klasami.</b> Użytkownicy znacznie częściej mają zdjęcie "
      f"({pct(rate['has_photo'][0])} vs {pct(rate['has_photo'][1])} botów), numer telefonu "
      f"({pct(rate['has_mobile'][0])} vs {pct(rate['has_mobile'][1])}) i pozwalają się dodać do znajomych "
      f"({pct(rate['can_add_as_friend'][0])} vs {pct(rate['can_add_as_friend'][1])}). Profil zamyka "
      f"{pct(rate['is_profile_closed'][0])} użytkowników i tylko {pct(rate['is_profile_closed'][1], 1)} botów. "
      f"Mediana liczby subskrybentów wynosi {subs_median[0]:.0f} u użytkowników i {subs_median[1]:.0f} u botów."),
    P(f"<b>Powtarzające się profile.</b> Spośród {int(dup_rows.sum())} zduplikowanych wierszy "
      f"{dup_by_class.get(1, 0)} to boty, a tylko {dup_by_class.get(0, 0)} - użytkownicy. Najczęstszy profil "
      f"powtarza się aż {int(top_profile['count'])} razy (boty: {int(top_profile['sum'])}, użytkownicy: "
      f"{int(top_profile['count'] - top_profile['sum'])}) - konta botów są więc często tworzone według "
      f"jednego szablonu. {len(conflicts)} wzorców profilu występuje z obiema etykietami ({conflict_rows} wierszy); "
      f"nawet idealny model pomyli się na co najmniej {min_errors} z nich ({pct(min_errors / n_obs, 1)} zbioru)."),
    P("2. Przygotowanie danych", h1),
    *bullets([
        f"<b>Braki danych jako informacja.</b> Dane pochodzą wyłącznie z widocznych części profilu, więc "
        f"brak wartości oznacza ukryte lub niewypełnione pole. Wartości <i>null</i> i „Unknown” zakodowano "
        f"jako <b>-1</b> zamiast je usuwać lub imputować.",
        "<b>Kodowanie.</b> Kolumnę <i>city</i> zamieniono na binarną <i>has_city</i>, a kolumny tekstowe "
        "przekonwertowano na typ numeryczny.",
        "<b>Wartości odstające pozostawiono</b> - nietypowe wartości aktywności są właśnie sygnałem bota, "
        "a ich usunięcie osłabiłoby zdolność modelu do rozpoznawania kont nieautentycznych.",
        "Cały proces zapisano jako <i>Pipeline</i> scikit-learn (czyszczenie → kodowanie → log-transformacja "
        "→ standaryzacja → selekcja cech), dzięki czemu te same kroki trafiają na zbiór uczący i walidacyjny.",
        "Rozkłady cech aktywności są silnie prawoskośne (większość kont ma wartości bliskie zera, nieliczne - "
        "ekstremalnie wysokie), stąd późniejsza transformacja logarytmiczna.",
    ]),
    PageBreak(),
]

# --- Strona 2: nowe cechy -----------------------------------------------------
def feature_fate(f):
    if f in num_to_drop:
        partner = next((g for g in scs.correlated_feature_sets_ if f in g), set()) - {f}
        partner = [p for p in partner if p not in num_to_drop] or list(partner)
        return f"usunięta - korelacja r &gt; 0,8 z <i>{partner[0]}</i>" if partner else "usunięta - korelacja"
    if f in cat_to_drop:
        return "usunięta - V Craméra &gt; 0,85"
    if f in selected_columns:
        return "<b>wybrana do modelu</b>"
    return "przeszła filtr korelacji, poza top 15 (MI)"


def class_stat(f):
    s = df[[f, "target"]]
    s = s[s[f] >= 0]
    agg = "mean" if f in ("profile_completeness", "unknown_count") else "median"
    g = s.groupby("target")[f].agg(agg)
    d = 1 if agg == "mean" else 3
    return fmt(g[0], d), fmt(g[1], d), "średnia" if agg == "mean" else "mediana"


formulas = {
    "profile_completeness": "liczba pól has_* równych 1",
    "unknown_count": "liczba pól o wartości „Unknown”",
    "like_rate": "avg_likes / (avg_views + 1)",
    "comment_rate": "avg_comments / (avg_views + 1)",
    "likes_per_subscriber": "avg_likes / (subscribers_count + 1)",
    "keyword_density": "avg_keywords / (avg_text_length + 1)",
}
ideas = {
    "profile_completeness": "boty rzadko uzupełniają profil",
    "unknown_count": "ukryte / niedostępne informacje",
    "like_rate": "zaangażowanie odbiorców na wyświetlenie",
    "comment_rate": "dyskusja pod postami",
    "likes_per_subscriber": "realny zasięg vs „kupieni” obserwujący",
    "keyword_density": "nasycenie tekstu słowami kluczowymi (spam)",
}
feat_rows = [["Nowa cecha", "Definicja", "Intuicja", "Użytk.", "Boty", "Wynik selekcji"]]
for f in new_features:
    u, b, _ = class_stat(f)
    feat_rows.append([f"<b>{f}</b>", formulas[f], ideas[f], u, b, feature_fate(f)])

story += [
    P("3. Dodatkowo skonstruowane cechy", h1),
    P("Na podstawie atrybutów bazowych utworzono 6 nowych cech opisujących kompletność profilu oraz "
      "relacje między wskaźnikami aktywności. Ilorazy liczono <b>przed</b> zakodowaniem braków jako -1, "
      "aby kod braku nie zniekształcał wyników; +1 w mianowniku chroni przed dzieleniem przez zero. "
      "Kolumny „Użytk.” i „Boty” podają średnią (cechy zliczeniowe) lub medianę wśród kont z dostępną "
      "wartością (ilorazy)."),
    table(feat_rows, [3.7 * cm, 3.7 * cm, 3.5 * cm, 1.2 * cm, 1.1 * cm, PAGE_W - 13.2 * cm]),
    Spacer(1, 6),
    *bullets([
        f"<b>profile_completeness</b> najlepiej rozdziela klasy: użytkownicy mają średnio "
        f"{class_stat('profile_completeness')[0]} uzupełnionych pól, boty tylko {class_stat('profile_completeness')[1]}. "
        f"Ma najwyższą informację wzajemną z klasą spośród wszystkich {len(mi_sorted)} cech po filtrze korelacji.",
        "Ilorazy aktywności przenoszą tę samą informację co cechy, z których powstały - po zakodowaniu "
        "braków jako -1 dominującym sygnałem jest sam fakt braku aktywności, stąd wysoka korelacja i "
        "ich usunięcie. To ważna obserwacja: <b>nowa cecha pomaga tylko wtedy, gdy wnosi informację, której "
        "nie ma w danych bazowych</b> (jak agregat 28 pól has_*).",
        "Boty niemal nigdy nie zamykają profilu, nie mają pseudonimu ani numeru telefonu i rzadziej "
        "pozwalają się dodać do znajomych - profil bota jest „pusty”, ale otwarty.",
    ]),
]

# --- Strona 3: przetwarzanie i selekcja ---------------------------------------
story += [
    P("4. Podział danych i selekcja cech", h1),
    *bullets([
        f"<b>Podział:</b> zbiór uczący 70% ({len(y_train)} kont) i walidacyjny 30% ({len(y_val)} kont), "
        "losowo z ustalonym ziarnem (random_state = 420). Wszystkie kroki dopasowywane są wyłącznie na zbiorze uczącym.",
        f"<b>Redundancja cech numerycznych:</b> korelacja Pearsona, próg 0,8 (SmartCorrelatedSelection) - "
        f"usunięto {len(num_to_drop)} z {len(bins['num'])} cech, m.in. większość ratio postów i "
        f"{sum(f in num_to_drop for f in new_features)} nowe cechy.",
        f"<b>Redundancja cech binarnych:</b> współczynnik V Craméra, próg 0,85 - usunięto {len(cat_to_drop)} "
        f"z {len(bins['cat'])} cech (np. pary has_first_name / has_last_name).",
        "<b>Skalowanie:</b> transformacja log(1 + x) dla silnie prawoskośnych zmiennych (subscribers_count, "
        "avg_likes, avg_views, avg_keywords, posting_frequency_days) z zachowaniem kodu -1, następnie standaryzacja.",
        "<b>Selekcja:</b> SelectKBest z informacją wzajemną - do modeli trafia 15 cech: "
        + ", ".join(f"<i>{c}</i>" if c not in new_features else f"<b>{c}</b>" for c in selected_columns) + ".",
    ]),
    Spacer(1, 4),
    figure(fig_mi, caption="Rys. 1. Informacja wzajemna cech z klasą (po filtrze korelacji). "
           "Zielony - nowa cecha; ciemnoniebieski - cecha bazowa wybrana do modelu."),
    Spacer(1, 4),
    P("<b>Spostrzeżenia:</b> najbardziej informatywne są cechy opisujące <b>kompletność i ustawienia profilu</b> "
      "(widoczność postów, dostępność audio, pseudonim, telefon, możliwość zaproszenia do grupy), a nie "
      "statystyki treści. Cechy aktywności (avg_views, avg_likes) są ważne, ale słabsze - dla większości "
      "botów przyjmują wartość brakującą lub zerową. Mediana wielu cech numerycznych wynosi -1, a rozkłady "
      f"avg_views, avg_likes i subscribers_count mają skośność od {fmt(skew_vals.min(), 0)} do "
      f"{fmt(skew_vals.max(), 0)}, co uzasadnia transformację logarytmiczną."),
]

# --- Strona 4: modele ------------------------------------------------------------
key_params = {
    "Las Losowy": ["n_estimators", "max_depth", "min_samples_leaf"],
    "Gradient Boosting": ["n_estimators", "learning_rate", "max_depth", "min_samples_leaf"],
    "Regresja Logistyczna": ["penalty", "C", "solver", "max_iter"],
}
model_rows = [["Model", "Parametry", "CV trafność<br/>(5 podzbiorów, zb. uczący)", "Trafność<br/>(zb. walidacyjny)"]]
for name, model in base_models.items():
    params = model.get_params()
    model_rows.append([
        f"<b>{name}</b>", ", ".join(f"{k}={params[k]}" for k in key_params[name]),
        f"{fmt(cv_scores[name].mean())} ± {fmt(cv_scores[name].std())}",
        fmt(valid_scores[name]["Trafność"]),
    ])
cv_gap = max(abs(cv_scores[m].mean() - valid_scores[m]["Trafność"]) for m in base_models)

story += [
    P("5. Modele klasyfikacyjne", h1),
    P("Porównano trzy techniki o różnej naturze - dwie zespołowe metody drzewiaste i model liniowy:"),
    *bullets([
        "<b>Las losowy</b> - wiele drzew decyzyjnych uczonych na próbach bootstrap i losowych podzbiorach "
        "cech; predykcja przez głosowanie. Redukuje wariancję pojedynczego drzewa.",
        "<b>Gradient Boosting</b> - drzewa budowane sekwencyjnie, każde koryguje błędy poprzednich "
        "(minimalizacja funkcji straty metodą gradientową). Zwykle najwyższa skuteczność, ale większe ryzyko przeuczenia.",
        "<b>Regresja logistyczna</b> - model liniowy z funkcją sigmoidalną i regularyzacją L2; "
        "interpretowalny punkt odniesienia.",
    ]),
    P("Parametry modeli ustawiono ręcznie, celowo ograniczając ich złożoność: płytkie drzewa (max_depth=5) i "
      "co najmniej 50 obserwacji w liściu zmniejszają ryzyko przeuczenia, a regresja logistyczna korzysta z "
      "domyślnej regularyzacji L2 (C=1). Stabilność modeli sprawdzono 5-krotną walidacją krzyżową (KFold) "
      "na zbiorze uczącym."),
    table(model_rows, [3.4 * cm, PAGE_W - 10.2 * cm, 3.6 * cm, 3.2 * cm]),
    Spacer(1, 6),
    figure(fig_cv, caption="Rys. 2. Trafność w każdym z 5 podzbiorów walidacji krzyżowej (kropki) i na zbiorze "
           "walidacyjnym (romb)."
           + (f" {best_model} jest najlepszy w każdym podzbiorze." if cv_best_every_fold else "")
           + (" Wynik walidacyjny każdego modelu mieści się w zakresie wyników CV." if val_in_cv_range else "")),
    Spacer(1, 4),
    *bullets([
        "Walidacja krzyżowa daje stabilne wyniki (rozrzut między podzbiorami ok. ±1 p.p.), więc ocena na "
        "pojedynczym zbiorze walidacyjnym jest wiarygodna.",
        f"Średnia trafność z walidacji krzyżowej różni się od trafności na zbiorze walidacyjnym o najwyżej "
        f"{fmt(cv_gap * 100, 1)} p.p. - wynik walidacyjny nie jest efektem przypadkowo korzystnego podziału.",
        "Kolejność modeli jest taka sama w każdej ocenie: Gradient Boosting > las losowy > regresja logistyczna.",
    ]),
]

# --- Strona 5: wyniki ---------------------------------------------------------
metrics = ["Trafność", "Czułość", "Specyficzność", "Precyzja", "F1 score", "AUC"]
res_rows = [["Model", "Zbiór"] + metrics]
bold = []
for name in base_models:
    tr, va = train_scores[name], valid_scores[name]
    res_rows.append([f"<b>{name}</b>", "uczący"] + [fmt(tr[m]) for m in metrics])
    res_rows.append(["", "walidacyjny"] + [fmt(va[m]) for m in metrics])
    bold.append(len(res_rows) - 1)
    res_rows.append(["", "<i>różnica</i>"] + [f"<i>{fmt(tr[m] - va[m] + 0.0)}</i>" for m in metrics])

gap = {m: train_scores[m]["Trafność"] - valid_scores[m]["Trafność"] for m in base_models}
bv = valid_scores[best_model]
story += [
    P("6. Wyniki: zbiór uczący vs walidacyjny", h1),
    P("Mierniki dla trzech modeli. Klasa pozytywna to <b>bot</b>: czułość - odsetek wykrytych botów, "
      "specyficzność - odsetek użytkowników poprawnie uznanych za ludzi, precyzja - odsetek trafnych alarmów. "
      "AUC liczone z prawdopodobieństw klasy „bot”."),
    table(res_rows, [3.4 * cm, 2.0 * cm] + [w * cm for w in (2.0, 1.9, 2.5, 2.0, 2.0, 1.8)], bold_rows=bold, zebra=False),
    Spacer(1, 6),
    figure(fig_trval, caption="Rys. 3. Mierniki na zbiorze uczącym (jaśniejsze słupki) i walidacyjnym (ciemniejsze). "
           "Wyraźna różnica widoczna jest tylko dla Gradient Boosting."),
    Spacer(1, 6),
    figure(fig_roc, caption=f"Rys. 4. Lewy: krzywe ROC na zbiorze walidacyjnym. Prawy: rozkład prawdopodobieństwa "
           f"klasy „bot” przewidzianego przez {best_model} - {pct(confident)} kont dostaje predykcję poniżej 0,1 "
           "lub powyżej 0,9."),
    Spacer(1, 4),
    *bullets([
        f"<b>{best_model}</b> jest najlepszy we wszystkich sześciu miernikach na zbiorze walidacyjnym "
        f"(trafność {fmt(bv['Trafność'])}, F1 {fmt(bv['F1 score'])}, AUC {fmt(bv['AUC'])}). "
        f"Jego czułość ({fmt(bv['Czułość'])}) przewyższa specyficzność ({fmt(bv['Specyficzność'])}) - "
        f"model rzadziej przepuszcza boty ({cms[best_model][1, 0]} pominiętych) niż myli ludzi z botami "
        f"({cms[best_model][0, 1]} fałszywych alarmów).",
        f"<b>Przeuczenie:</b> las losowy i regresja logistyczna mają niemal identyczne wyniki na obu zbiorach "
        f"(różnica trafności {fmt(gap['Las Losowy'] + 0.0)} i {fmt(gap['Regresja Logistyczna'] + 0.0)}). "
        f"Gradient Boosting jest o {fmt(gap['Gradient Boosting'] * 100, 1)} p.p. lepszy na zbiorze uczącym - "
        "lekkie przeuczenie, które nie przeszkadza mu w osiąganiu najlepszych wyników walidacyjnych.",
        f"Wszystkie modele osiągają AUC co najmniej {fmt(min(v['AUC'] for v in valid_scores.values()))} - klasy są dobrze separowalne już przy 15 cechach; "
        "przewaga modeli drzewiastych nad liniowym wynika z nieliniowych interakcji cech binarnych.",
    ]),
    Spacer(1, 4),
    figure(fig_cms, caption=f"Rys. 5. Macierze pomyłek na zbiorze walidacyjnym ({len(y_val)} kont)."),
    Spacer(1, 4),
    *bullets([
        f"{best_model} częściej myli użytkownika z botem ({cms[best_model][0, 1]}) niż przepuszcza bota "
        f"({cms[best_model][1, 0]}). Pomyłki dotyczą głównie kont nietypowych: pominięte boty mają średnio {fmt(err_pc['bot_missed'], 1)} "
        f"uzupełnionych pól (poprawnie wykryte: {fmt(err_pc['bot_ok'], 1)}), a użytkownicy uznani za boty - "
        f"tylko {fmt(err_pc['user_false'], 1)} (poprawnie rozpoznani: {fmt(err_pc['user_ok'], 1)}). Model myli "
        "więc „puste” konta ludzi i „starannie uzupełnione” boty.",
    ]),
]

# --- Strona 6: ważność cech i wnioski ------------------------------------------
story += [
    P("7. Ważność cech", h1),
    figure(fig_imp, caption="Rys. 6. Osiem najważniejszych cech w każdym modelu (zielony - nowa cecha). "
           "Las losowy i Gradient Boosting: spadek nieczystości; regresja logistyczna: |współczynnik| po standaryzacji."),
    Spacer(1, 2),
    P("Modele opierają się głównie na ustawieniach i kompletności profilu (<i>has_nickname</i>, "
      "<i>can_invite_to_group</i>, <i>all_posts_visible</i>, <i>audio_available</i>, <i>has_mobile</i>), a nie "
      "na statystykach treści. Modele drzewiaste rozkładają ważność dość równomiernie, natomiast regresja "
      "logistyczna jest zdominowana przez <i>has_nickname</i>. Nowa cecha <b>profile_completeness</b> "
      "znalazła się wśród ośmiu najważniejszych cech obu modeli drzewiastych."),
    P("8. Wnioski i spostrzeżenia", h1),
    *bullets([
        "<b>Boty to profile puste, ale otwarte:</b> rzadko uzupełniają dane, nie mają pseudonimu, telefonu "
        "ani zdjęcia, prawie nigdy nie zamykają profilu i generują niewiele reakcji. Wiele z nich to "
        f"identyczne kopie jednego szablonu ({dup_by_class.get(1, 0)} z {class_counts[1]} botów to duplikaty).",
        "<b>Brak danych niesie informację.</b> Zakodowanie braków jako -1 zamiast ich imputacji było kluczowe - "
        "sam fakt ukrycia pola jest jednym z najsilniejszych sygnałów klasy.",
        "<b>Inżynieria cech:</b> z 6 nowych cech najbardziej przydatna okazała się agregująca "
        "<i>profile_completeness</i>; ilorazy aktywności okazały się redundantne względem cech bazowych.",
        f"<b>Najlepszy model:</b> {best_model} (F1 {fmt(bv['F1 score'])}, AUC {fmt(bv['AUC'])}) - "
        "wysoka czułość jest pożądana przy wykrywaniu botów. Gdy ważniejsza jest stabilność i brak przeuczenia, "
        f"dobrą alternatywą jest las losowy; regresja logistyczna daje ok. "
        f"{fmt((bv['Trafność'] - valid_scores['Regresja Logistyczna']['Trafność']) * 100, 1)} p.p. niższą "
        "trafność, ale jest najprostsza do interpretacji.",
        f"<b>Ograniczenie:</b> w danych występują powtarzające się profile - {dup_share * 100:.0f}% kont "
        "walidacyjnych ma identyczny odpowiednik w zbiorze uczącym. Wyniki walidacyjne mogą być przez to "
        "nieco zbyt optymistyczne, a różnice uczący/walidacyjny zaniżone; w dalszej pracy warto usunąć "
        "duplikaty przed podziałem.",
    ]),
    Spacer(1, 4),
    P("<b>Kody:</b> pełna analiza i przygotowanie danych - <i>analysis.ipynb</i>; generowanie raportu - "
      "<i>report/make_report.py</i> (wyniki raportu liczone są bezpośrednio z kodu notatnika).", small),
]

doc = SimpleDocTemplate(str(OUT_DIR / "raport.pdf"), pagesize=A4, leftMargin=1.6 * cm,
                        rightMargin=1.6 * cm, topMargin=1.4 * cm, bottomMargin=1.6 * cm,
                        title="Klasyfikacja użytkowników i botów - raport",
                        author="A. Siwek, M. Pszczółkowski, K. Pracki")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(f"Zapisano {OUT_DIR / 'raport.pdf'}; najlepszy model: {best_model}; duplikaty: {dup_share:.1%}")
