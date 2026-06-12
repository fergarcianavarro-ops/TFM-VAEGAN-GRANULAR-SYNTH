from ..common import *
from ..data.audio_utils import save_current_plot

def plot_latent_pca_and_histogram(codebook, subdir="latent_analysis"):
    cb_np = codebook.detach().cpu().numpy()

    # PCA
    N_plot = min(3000, len(cb_np))
    idx_pca = np.random.choice(len(cb_np), N_plot, replace=False)
    cb_sub = cb_np[idx_pca]

    pca = PCA(n_components=2)
    z2d = pca.fit_transform(cb_sub)
    var_exp = pca.explained_variance_ratio_

    df_pca = pd.DataFrame({"PC1": z2d[:, 0], "PC2": z2d[:, 1], "order": np.arange(N_plot)})

    fig, ax = plt.subplots(figsize=(8, 6.5))
    fig.suptitle("Estructura del espacio latente", fontsize=15, fontweight="bold", y=1.02)

    scatter = ax.scatter(df_pca["PC1"], df_pca["PC2"], c=df_pca["order"], cmap="viridis", s=12, alpha=0.55, linewidths=0)

    sns.kdeplot(data=df_pca, x="PC1", y="PC2", levels=5, color="black", linewidths=0.8, alpha=0.35, ax=ax)

    cbar = fig.colorbar(scatter, ax=ax, shrink=0.92)
    cbar.set_label("Índice en codebook")

    ax.set_title(f"PCA del codebook latente ({N_plot} vectores)", fontweight="bold")
    ax.set_xlabel(f"PC1 ({var_exp[0]:.1%} var. explicada)")
    ax.set_ylabel(f"PC2 ({var_exp[1]:.1%} var. explicada)")

    ax.text(
        0.02, 0.98,
        f"Varianza explicada total: {(var_exp[0] + var_exp[1]):.1%}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.85, edgecolor="0.8")
    )

    ax.grid(True, alpha=0.25)
    sns.despine(ax=ax)
    plt.tight_layout()
    save_current_plot("latent_pca.png", subdir=subdir)

    # Histograma
    latent_values = cb_np.flatten()
    df_latent = pd.DataFrame({"latent_value": latent_values})

    fig, ax = plt.subplots(figsize=(8, 4.8))
    fig.suptitle("Distribución de los valores latentes", fontsize=15, fontweight="bold", y=1.03)

    sns.histplot(
        data=df_latent,
        x="latent_value",
        bins=80,
        stat="density",
        kde=True,
        color=sns.color_palette("deep")[0],
        alpha=0.55,
        edgecolor=None,
        line_kws={"linewidth": 2},
        ax=ax
    )

    x_lin = np.linspace(-4, 4, 400)
    prior_pdf = np.exp(-0.5 * x_lin**2) / np.sqrt(2 * np.pi)

    ax.plot(x_lin, prior_pdf, linestyle="--", linewidth=2.0, color="crimson", label="Prior N(0,1)")
    ax.axvline(0, color="black", linestyle=":", linewidth=1.2, alpha=0.7)

    ax.set_title("Distribución de valores latentes vs prior gaussiano", fontweight="bold")
    ax.set_xlabel("Valor latente")
    ax.set_ylabel("Densidad")

    mu_lat = latent_values.mean()
    std_lat = latent_values.std()

    ax.text(
        0.98, 0.98,
        f"Media = {mu_lat:.3f}\nDesv. típ. = {std_lat:.3f}",
        transform=ax.transAxes,
        va="top",
        ha="right",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.85, edgecolor="0.8")
    )

    ax.legend(frameon=True)
    ax.grid(True, alpha=0.25)
    sns.despine(ax=ax)
    plt.tight_layout()
    save_current_plot("latent_histogram.png", subdir=subdir)

