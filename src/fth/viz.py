"""Plot helpers for check figures. Figures with CAMUS frames must carry CAMUS_CREDIT."""
CAMUS_CREDIT = ("CAMUS (Leclerc et al., IEEE TMI 2019), CC BY-NC-SA 4.0; "
                "annotations added, frame otherwise unchanged")

COLORS = {"lv": "red", "la": "deepskyblue", "myo": "lime", "wall_l": "orange",
          "wall_r": "magenta"}


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def draw_box(ax, box, color, label=None, lw=1.5, fontsize=9):
    import matplotlib.pyplot as plt
    if box is None:
        return
    ax.add_patch(plt.Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False,
                               ec=color, lw=lw))
    if label:
        ax.text(box[0], box[1] - 3, label, color=color, fontsize=fontsize, va="bottom",
                ha="left", bbox=dict(facecolor="black", alpha=0.5, pad=1, lw=0))
