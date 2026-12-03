"""Что делают сети итоговой проверки: постоянный сдвиг по классам или решения по времени. Только чтение сохранённых сетей,
на вердикт не влияет.

    .venv/Scripts/python research/neural_explain.py
"""
import math
import sys

import numpy as np
import torch

from ram.neural import judge, model as M, panel, train as T
from ram.neural.model import Config
from ram.neural.panel import CLASSES

C, GROUPS = Config(soft=0.0), ["price", "macro"]


def sr(x: torch.Tensor) -> torch.Tensor:
    return x.mean(-1) / x.std(-1) * math.sqrt(52)


@torch.no_grad()
def train_means(net, d, f) -> torch.Tensor:
    """The network's mean tilt of each class on the weeks before the test: a constant rule with nothing of the test in it."""
    b = T.Sampler(d, 0, f.start, 0.0, 5).batch(400)
    t = net(b.x, b.cls, b.on)[0][:, :, M.FIELD - 1:].mean(0)
    out = torch.zeros(len(CLASSES), device=t.device)
    for c in range(len(CLASSES)):
        m = (b.cls == c)[:, None, :].expand_as(t)
        out[c] = t[m].mean() if bool(m.any()) else 0.0
    return out


@torch.no_grad()
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = panel.load()
    for name, tests in (("разработка", T.DEV), ("итог", T.FINAL)):
        rows, ru_t = [], []
        for test in tests:
            net, d, f = T.trained(p, GROUPS, C, test, 1)
            const = train_means(net, d, f)
            b = T.Sampler(d, f.start, f.end, 0.0, 99).batch(judge.WORLD_BASKETS)
            t = net(b.x, b.cls, b.on)[0][:, :, M.FIELD - 1:].mean(0)
            s0 = sr(b.x0)
            trend = b.cls == CLASSES.index("trend")

            def gain(tilt):
                return float((sr(M.book(M.weights(b.base, tilt), b.r)[0]) - s0).mean())
            fixed = const[b.cls][:, None, :].expand_as(t)
            only_trend = torch.where(trend[:, None, :], t, torch.zeros_like(t))
            no_trend = torch.where(trend[:, None, :], torch.zeros_like(t), t)
            cut = torch.where(trend[:, None, :], -torch.ones_like(t), torch.zeros_like(t))
            rows.append((gain(t), gain(fixed), gain(only_trend), gain(no_trend), gain(cut)))
            on = {CLASSES[c]: round(float(t[(b.cls == c)[:, None, :].expand_as(t)].mean()), 2)
                  for c in range(len(CLASSES)) if bool((b.cls == c).any())}
            ru = judge.Russia(p, f.start, f.end)
            tr, _, _ = T.tilts(net, d, ru.cols, ru.on, f.start, f.end)
            ru_t.append((test[0], np.where(ru.on[f.start:f.end], tr, np.nan)))
            print(f"{test[0]} средний сдвиг по классам: {on}")
        print(f"=== {name}: прирост Шарпа на мировых корзинах — сеть / её постоянный сдвиг по классам из прошлого / только блок "
              "тренда / всё, кроме тренда / тренд просто убран")
        for test, r in zip(tests, rows):
            print(f"  {test[0]}: " + "  ".join(f"{x:+.2f}" for x in r))
        print("  среднее: " + "  ".join(f"{x:+.2f}" for x in np.mean(rows, axis=0)))
        print("  сдвиг на российских блоках (среднее ± разброс по неделям):")
        with np.errstate(all="ignore"):
            for y, t in ru_t:
                print(f"  {y}: " + "  ".join(f"{i[3:]} {np.nanmean(t[:, j]):+.2f}±{np.nanstd(t[:, j]):.2f}" for j, i in enumerate(ru.ids)))


main()
