# -*- coding: utf-8 -*-
"""Generate comprehensive thesis charts from existing evaluation data.
Self-contained: no dataset needed, all numbers are hardcoded from output_evaluasi/*.txt and logs.
Output: OUTDIR (default ./grafik_analisis)
"""
import os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "grafik_analisis"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 11, "axes.titleweight": "bold"})
CB = "#1f77b4"
GREEN = "#2ca02c"
RED = "#d62728"

# ---------------------------------------------------------------- data
CLASSES = ["GMB1","GMB2","GMB3","GMB4","GMB5","GMB6","GMB7","GMB8","GMB9","GMB10","GMB11","GMB TRI"]
DIST = [260,246,255,265,254,271,242,219,263,264,274,253]

# P, R, F1 per class (full 608) for each architecture
vgg = dict(acc=74.34, rows=[(72.88,82.69,77.48),(52.08,51.02,51.55),(71.19,82.35,76.36),(90.32,52.83,66.67),(90.91,100,95.24),(88.14,96.30,92.04),(69.44,52.08,59.52),(64.71,76.74,70.21),(77.55,73.08,75.25),(62.96,65.38,64.15),(77.55,70.37,73.79),(75.86,88.00,81.48)])
inc = dict(acc=69.24, rows=[(65.52,73.08,69.09),(55.77,59.18,57.43),(86.96,78.43,82.47),(61.11,62.26,61.68),(90.38,94,92.16),(94.44,94.44,94.44),(50.98,54.17,52.53),(83.33,58.14,68.49),(70,53.85,60.87),(46.67,40.38,43.30),(61.29,70.37,65.52),(70.31,90,78.95)])
xcl = dict(acc=71.71, rows=[(72.41,80.77,76.36),(65.96,63.27,64.58),(89.36,82.35,85.71),(64.41,71.70,67.86),(75.76,100,86.21),(95.65,81.48,88.00),(54.35,52.08,53.19),(90.62,67.44,77.33),(76.47,50,60.47),(45.16,53.85,49.12),(69.23,66.67,67.92),(76.27,90,82.57)])
xcl_best = dict(acc=86.68, rows=[(84.21,92.31,88.07),(82.00,83.67,82.83),(92.45,96.08,94.23),(96.97,60.38,74.42),(90.91,100,95.24),(98.11,96.30,97.20),(97.14,70.83,81.93),(92.86,90.70,91.76),(90.91,76.92,83.33),(69.23,86.54,76.92),(84.21,88.89,86.49),(76.56,98.00,85.96)])
xcl_tflite = dict(acc=86.51, rows=[(85.71,92.31,88.89),(80.39,83.67,82.00),(92.59,98.04,95.24),(94.12,60.38,73.56),(90.91,100,95.24),(100,96.30,98.11),(97.14,70.83,81.93),(90.48,88.37,89.41),(89.13,78.85,83.67),(69.84,84.62,76.52),(84.21,88.89,86.49),(76.19,96.00,84.96)])
stack = dict(acc=90.95, rows=[(90.57,92.31,91.43),(91.84,91.84,91.84),(94.23,96.08,95.15),(91.49,81.13,86.00),(98.04,100,99.01),(100,100,100),(88.64,81.25,84.78),(89.13,95.35,92.13),(93.62,84.62,88.89),(80.36,86.54,83.33),(87.27,88.89,88.07),(87.04,94.00,90.38)])

arch_acc = [("VGG16", 74.34), ("InceptionV3", 69.24), ("Xception", 71.71)]
arch_metrics = {
    "VGG16":      (74.34, 74.78, 74.34, 73.85),
    "InceptionV3":(69.24, 69.66, 69.24, 69.01),
    "Xception":   (71.71, 72.87, 71.71, 71.61),
}
tflite = [
    ("VGG16", 78.95, 81.66, 78.95, 78.88, 14.1, 113.2),
    ("InceptionV3", 69.57, 70.06, 69.57, 69.47, 21.1, 81.2),
    ("Xception (komparasi)", 71.55, 72.34, 71.55, 71.37, 20.6, 273.0),
    ("Xception (terbaik)", 86.51, 87.55, 86.51, 86.32, 21.1, 272.2),
]
prog = [("Baseline\n(82.14%)", 82.14), ("Xception\n(.keras)", 86.68), ("Ensemble2+TTA\n(88.16%)", 88.16),
        ("Stacking6+RF\n(90.79%)", 90.79), ("Stacking6+LogReg\n(90.95%)", 90.95)]
lr_rows = [("0.1",54.8,49.6),("0.01",91.7,86.4),("0.001",97.4,94.8),("0.0001*",98.6,97.2),("0.00005",98.1,96.4)]
ep_rows = [("20",91.8,90.3),("40",96.1,95.0),("60",98.0,96.8),("80",98.6,97.2)]

def p(r): return r[0]
def rec(r): return r[1]
def f1(r): return r[2]

# ---------------------------------------------------------------- 1 class dist
def fig_class_dist():
    fig, ax = plt.subplots(figsize=(9,3.6))
    colors = [RED if c in ("GMB8",) else CB for c in CLASSES]
    ax.bar(CLASSES, DIST, color=colors)
    ax.axhline(255, ls="--", c="gray", lw=1)
    ax.text(11.4, 262, "rata-rata 255.5", ha="right", fontsize=8, color="gray")
    ax.set_ylabel("Jumlah citra"); ax.set_title("Distribusi citra per kelas (total 3.066)")
    for i, v in enumerate(DIST):
        ax.text(i, v+3, str(v), ha="center", fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/01_distribusi_kelas.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 2 arch compare
def fig_arch_compare():
    models = list(arch_metrics.keys()); mets = ["Accuracy","Precision","Recall","F1"]
    x = np.arange(len(models)); w = 0.2
    fig, ax = plt.subplots(figsize=(7.5,4))
    for j, m in enumerate(mets):
        vals = [arch_metrics[k][j] for k in models]
        ax.bar(x + (j-1.5)*w, vals, w, label=m)
        for xi, v in zip(x + (j-1.5)*w, vals):
            ax.text(xi, v+0.4, f"{v:.1f}", ha="center", fontsize=6)
    ax.set_xticks(x); ax.set_xticklabels(models)
    ax.set_ylabel("Nilai (%)"); ax.set_ylim(60, 80)
    ax.set_title("Perbandingan arsitektur — protokol komparasi standar (.keras, 608 validasi)")
    ax.legend(ncol=4, loc="upper center", fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/02_perbandingan_arsitektur.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 3 per-class F1 all arch
def fig_perclass_f1_all():
    fig, ax = plt.subplots(figsize=(9,3.8))
    x = np.arange(len(CLASSES)); w = 0.26
    ax.bar(x-w, [f1(r) for r in vgg["rows"]], w, label="VGG16", color="#aec7e8")
    ax.bar(x,   [f1(r) for r in inc["rows"]], w, label="InceptionV3", color="#ffbb78")
    ax.bar(x+w, [f1(r) for r in xcl["rows"]], w, label="Xception", color="#98df8a")
    ax.set_xticks(x); ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_ylabel("F1-score (%)"); ax.set_ylim(0,105)
    ax.set_title("F1 per kelas — 3 arsitektur (protokol komparasi)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/03_f1_perkelas_arsitektur.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 4 xception best per class hmap
def fig_xception_heatmap():
    P = [p(r) for r in xcl_best["rows"]]; R = [rec(r) for r in xcl_best["rows"]]; F = [f1(r) for r in xcl_best["rows"]]
    data = np.array([P, R, F]); labels = ["Precision","Recall","F1"]
    fig, ax = plt.subplots(figsize=(9,3.2))
    im = ax.imshow(data, cmap="YlGn", vmin=50, vmax=100, aspect="auto")
    ax.set_xticks(range(len(CLASSES))); ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(3)); ax.set_yticklabels(labels)
    for i in range(3):
        for j in range(12):
            ax.text(j, i, f"{data[i,j]:.0f}", ha="center", va="center", fontsize=7)
    ax.set_title(f"Xception terbaik (.keras, Acc=86.68%) — metrik per kelas")
    fig.colorbar(im, fraction=0.03); fig.tight_layout(); fig.savefig(f"{OUT}/04_xception_heatmap.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 5 keras vs tflite degradation
def fig_degradation():
    fig, axes = plt.subplots(1, 2, figsize=(10,3.8))
    classes = np.arange(len(CLASSES))
    axes[0].plot(classes, [f1(r) for r in xcl_best["rows"]], "o-", label=".keras (86.68%)", color=CB)
    axes[0].plot(classes, [f1(r) for r in xcl_tflite["rows"]], "s--", label="TFLite int8 (86.51%)", color=RED)
    axes[0].set_xticks(classes); axes[0].set_xticklabels(CLASSES, rotation=45, ha="right")
    axes[0].set_ylabel("F1 (%)"); axes[0].set_title("Degradasi kuantisasi per kelas")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    global_ = [("Accuracy",86.68,86.51),("Precision",87.92,87.55),("Recall",86.68,86.51),("F1-weighted",86.48,86.32)]
    xx = np.arange(len(global_)); w = 0.35
    axes[1].bar(xx-w/2, [g[1] for g in global_], w, label=".keras", color=CB)
    axes[1].bar(xx+w/2, [g[2] for g in global_], w, label="TFLite", color=RED)
    axes[1].set_xticks(xx); axes[1].set_xticklabels([g[0] for g in global_])
    axes[1].set_ylim(80,90); axes[1].set_title("Metrik global")
    axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=0.3)
    for i,g in enumerate(global_):
        axes[1].text(i-w/2, g[1]+0.1, f"{g[1]:.1f}", ha="center", fontsize=6)
        axes[1].text(i+w/2, g[2]+0.1, f"{g[2]:.1f}", ha="center", fontsize=6)
    fig.tight_layout(); fig.savefig(f"{OUT}/05_degradasi_kuantisasi.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 6 TFLite scatter
def fig_tflite_scatter():
    fig, ax = plt.subplots(figsize=(7.5,4.2))
    names, accs, sizes, times = [], [], [], []
    for name, acc, psc, rec, f1, size, time in tflite:
        names.append(name); accs.append(acc); sizes.append(size); times.append(time)
    sc = ax.scatter(times, accs, s=[sz*10 for sz in sizes], c=range(len(names)), cmap="viridis", alpha=0.8)
    for n, t, a in zip(names, times, accs):
        ax.annotate(f"{n}\n({a:.1f}%)", (t, a), textcoords="offset points", xytext=(6, -6), fontsize=7)
    ax.set_xlabel("Waktu inferensi (ms) — CPU desktop"); ax.set_ylabel("Accuracy (%)")
    ax.set_title("TFLite Android: akurasi vs kecepatan (ukuran titik = ukuran file)")
    ax.grid(alpha=0.3)
    fig.colorbar(sc, label="urutan", fraction=0.03)
    fig.tight_layout(); fig.savefig(f"{OUT}/06_tflite_scatter.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 7 improvement progression
def fig_prog():
    fig, ax = plt.subplots(figsize=(8,4))
    labels = [s[0] for s in prog]; vals = [s[1] for s in prog]
    colors = [CB,CB,CB,GREEN,GREEN]
    bars = ax.bar(labels, vals, color=colors)
    ax.axhline(90, ls="--", c=RED, lw=1.5)
    ax.text(0, 90.4, "target 90%", color=RED, fontsize=8)
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+0.3, f"{v:.2f}%", ha="center", fontsize=8)
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(78, 94)
    ax.set_title("Perjalanan peningkatan akurasi hingga >90%")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/07_peningkatan_akurasi.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 8 stacking per-class improvement
def fig_stack_gain():
    single = [f1(r) for r in xcl_best["rows"]]
    stacked = [f1(r) for r in stack["rows"]]
    gain = [s - g for s, g in zip(stacked, single)]
    fig, ax = plt.subplots(figsize=(9,4))
    x = np.arange(len(CLASSES))
    colors = [GREEN if g > 0 else RED for g in gain]
    ax.bar(x, gain, color=colors)
    ax.bar(x, single, bottom=[0]*12, color=CB, alpha=0.0, label="_nolegend_")
    ax.axhline(0, color="k", lw=1)
    for i, g in enumerate(gain):
        ax.text(i, g + (1 if g>=0 else -3.5), f"{g:+.1f}", ha="center", fontsize=7,
                color=GREEN if g>0 else RED)
    ax.set_xticks(x); ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_ylabel("Selisih F1 (Stacking − Xception tunggal) (%)")
    ax.set_title("Peningkatan F1 per kelas — Stacking 6 CNN+LogReg vs Xception tunggal")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/08_stacking_perkelas_gain.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 9 learning rate
def fig_lr():
    fig, ax = plt.subplots(figsize=(7.5,4))
    lrs = [s[0] for s in lr_rows]; tr = [s[1] for s in lr_rows]; va = [s[2] for s in lr_rows]
    x = np.arange(len(lrs))
    ax.bar(x-0.15, tr, 0.3, label="Training acc", color=CB)
    ax.bar(x+0.15, va, 0.3, label="Validation acc", color="#ffbb78")
    for i,(t,v) in enumerate(zip(tr,va)):
        ax.text(i-0.15, t+0.5, f"{t:.1f}", ha="center", fontsize=6)
        ax.text(i+0.15, v+0.5, f"{v:.1f}", ha="center", fontsize=6)
    ax.set_xticks(x); ax.set_xticklabels(lrs)
    ax.set_xlabel("Learning rate"); ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(40,100); ax.set_title("Pengaruh learning rate terhadap konvergensi")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/09_learning_rate.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 10 epochs
def fig_epoch():
    fig, ax = plt.subplots(figsize=(7,4))
    ep = [s[0] for s in ep_rows]; tr = [s[1] for s in ep_rows]; va = [s[2] for s in ep_rows]
    x = np.arange(len(ep))
    ax.plot(x, tr, "o-", label="Training acc", color=CB)
    ax.plot(x, va, "s--", label="Validation acc", color=RED)
    for i,(t,v) in enumerate(zip(tr,va)):
        ax.text(i, t+0.4, f"{t:.1f}", ha="center", fontsize=7)
        ax.text(i, v-1.6, f"{v:.1f}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([f"{e} epoch" for e in ep])
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(85,100)
    ax.set_title("Pengaruh jumlah epoch (best epoch 56, early stop 68)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/10_epoch.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 11 integrasi waktu
def fig_integration():
    stages = ["Preprocessing","Inferensi","Unggah\ncitra","Penyimpanan\nmetadata","Penampilan\nriwayat"]
    mean = [84,119,392,96,165]; sd = [11,9,74,18,26]
    fig, ax = plt.subplots(figsize=(7.5,4))
    bars = ax.bar(stages, mean, yerr=sd, capsize=5, color=CB, alpha=0.9)
    for b, m in zip(bars, mean):
        ax.text(b.get_x()+b.get_width()/2, m+20, f"{m} ms", ha="center", fontsize=7)
    ax.axhline(856, ls="--", c=RED, lw=1.5)
    ax.text(4.4, 860, "total 856 ms", ha="right", color=RED, fontsize=8)
    ax.set_ylabel("Waktu (ms)"); ax.set_ylim(0, 1000)
    ax.set_title("Rincian waktu respons end-to-end (± SD, 50 ulangan)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/11_integrasi_waktu.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 12 confusion heatmap (per-class P/R/F1 final)
def fig_confusion_like():
    P = [p(r) for r in xcl_tflite["rows"]]; R = [rec(r) for r in xcl_tflite["rows"]]
    data = np.array([P, R]); labels = ["Precision","Recall"]
    fig, ax = plt.subplots(figsize=(9,2.8))
    im = ax.imshow(data, cmap="Blues", vmin=50, vmax=100, aspect="auto")
    ax.set_xticks(range(12)); ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(2)); ax.set_yticklabels(labels)
    for i in range(2):
        for j in range(12):
            ax.text(j, i, f"{data[i,j]:.1f}", ha="center", va="center", fontsize=8)
    ax.set_title("Xception TFLite — Precision & Recall per kelas (Acc=86.51%)")
    fig.colorbar(im, fraction=0.03); fig.tight_layout(); fig.savefig(f"{OUT}/12_tflite_pr.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 13 per-class comparison final vs stacking heatmap
def fig_final_vs_stack():
    F_s = [f1(r) for r in xcl_best["rows"]]; F_st = [f1(r) for r in stack["rows"]]
    data = np.array([F_s, F_st]); labels = ["Xception (86.68%)","Stacking (90.95%)"]
    fig, ax = plt.subplots(figsize=(9,2.8))
    im = ax.imshow(data, cmap="YlGn", vmin=70, vmax=100, aspect="auto")
    ax.set_xticks(range(12)); ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(2)); ax.set_yticklabels(labels)
    for i in range(2):
        for j in range(12):
            ax.text(j, i, f"{data[i,j]:.1f}", ha="center", va="center", fontsize=8)
    ax.set_title("Perbandingan F1 per kelas — Model tunggal vs Stacking")
    fig.colorbar(im, fraction=0.03); fig.tight_layout(); fig.savefig(f"{OUT}/13_single_vs_stacking.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 14 learning curves from logs
def parse_log(path, prefix="S1"):
    ep, tril, tracc, vall, valacc = [],[],[],[],[]
    with open(path) as f:
        for line in f:
            m = re.search(r"epoch (\d+): loss=([\d.e+-]+) acc=([\d.]+) val_loss=([\d.e+-]+) val_acc=([\d.]+)", line)
            if m:
                ep.append(int(m.group(1))); tril.append(float(m.group(2))); tracc.append(float(m.group(3))*100)
                vall.append(float(m.group(4))); valacc.append(float(m.group(5))*100)
    return ep, tril, tracc, vall, valacc

def fig_learning_curves():
    fig, axes = plt.subplots(1, 3, figsize=(13,3.8), sharex=True)
    logs = [("VGG16", "output_evaluasi/log_train_vgg16.txt"),
            ("InceptionV3", "output_evaluasi/log_train_inception.txt"),
            ("Xception", "output_evaluasi/log_train_xception.txt")]
    for ax, (name, path) in zip(axes, logs):
        ep, tril, tracc, vall, valacc = parse_log(path)
        ax.plot(ep, tracc, "o-", label="Training acc", color=CB, markersize=3)
        ax.plot(ep, valacc, "s--", label="Validation acc", color=RED, markersize=3)
        ax.set_title(f"{name} — kurva pelatihan (2 tahap)")
        ax.set_ylim(0, 100); ax.grid(alpha=0.3); ax.legend(fontsize=7)
        ax.set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    fig.tight_layout(); fig.savefig(f"{OUT}/14_kurva_training.png", dpi=150); plt.close(fig)

def fig_loss_curves():
    fig, axes = plt.subplots(1, 3, figsize=(13,3.8), sharex=True)
    logs = [("VGG16", "output_evaluasi/log_train_vgg16.txt"),
            ("InceptionV3", "output_evaluasi/log_train_inception.txt"),
            ("Xception", "output_evaluasi/log_train_xception.txt")]
    for ax, (name, path) in zip(axes, logs):
        ep, tril, tracc, vall, valacc = parse_log(path)
        ax.plot(ep, tril, "o-", label="Training loss", color=CB, markersize=3)
        ax.plot(ep, vall, "s--", label="Validation loss", color=RED, markersize=3)
        ax.set_title(f"{name} — kurva loss")
        ax.set_ylim(0, max(max(tril), max(vall))*1.1); ax.grid(alpha=0.3); ax.legend(fontsize=7)
        ax.set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    fig.tight_layout(); fig.savefig(f"{OUT}/15_kurva_loss.png", dpi=150); plt.close(fig)

if __name__ == "__main__":
    fig_class_dist(); fig_arch_compare(); fig_perclass_f1_all(); fig_xception_heatmap()
    fig_degradation(); fig_tflite_scatter(); fig_prog(); fig_stack_gain()
    fig_lr(); fig_epoch(); fig_integration(); fig_confusion_like()
    fig_final_vs_stack(); fig_learning_curves(); fig_loss_curves()
    print("GRAFIK SELESAI ->", OUT)