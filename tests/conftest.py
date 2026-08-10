from __future__ import annotations

from pathlib import Path

import pytest

from lecture2pdf.config import Settings
from lecture2pdf.models import LectureDoc, Section, Slide

BODY_1 = r"""Рассмотрим последовательность частичных сумм ряда. Если предел
существует, ряд называется **сходящимся**, иначе — *расходящимся*.

Основной критерий выглядит так:

$$\sum_{n=1}^{\infty} a_n = \lim_{N \to \infty} \sum_{n=1}^{N} a_n$$

Ключевые признаки:

- признак сравнения: если $0 \le a_n \le b_n$ и $\sum b_n$ сходится, то сходится и $\sum a_n$;
- признак Даламбера через $\lim_{n\to\infty} \frac{a_{n+1}}{a_n}$;
  - частный случай при $q < 1$;
- интегральный признак Коши.

#### Замечание о скорости сходимости

Скорость оценивается остатком $R_N = \sum_{n>N} a_n$, для геометрической
прогрессии $R_N = \frac{q^{N+1}}{1-q}$.
"""

BODY_2 = r"""Матричная запись метода наименьших квадратов приводит к нормальному уравнению.

$$\begin{aligned}
\hat\beta &= (X^\top X)^{-1} X^\top y \\
\operatorname{Var}(\hat\beta) &= \sigma^2 (X^\top X)^{-1}
\end{aligned}$$

Матрица плана в простейшем случае:

$$X = \begin{pmatrix} 1 & x_1 \\ 1 & x_2 \end{pmatrix}$$

| Обозначение | Смысл |
|---|---|
| $X$ | матрица плана |
| $\hat\beta$ | оценка коэффициентов |

Проверка на данных:

```python
beta = np.linalg.solve(X.T @ X, X.T @ y)
```

Здесь важен `rank(X)`: при неполном ранге решение не единственно.
"""


@pytest.fixture
def cfg(tmp_path: Path) -> Settings:
    return Settings(work_root=tmp_path / "work")


@pytest.fixture
def slide_image(tmp_path: Path) -> Path:
    from PIL import Image, ImageDraw

    path = tmp_path / "slide_001.png"
    img = Image.new("RGB", (960, 540), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, 920, 120], fill="#1F4E79")
    draw.text((60, 70), "Числовые ряды", fill="white")
    draw.text((60, 200), "Критерий сходимости", fill="black")
    img.save(path)
    return path


@pytest.fixture
def doc(slide_image: Path) -> LectureDoc:
    return LectureDoc(
        title="Числовые ряды и метод наименьших квадратов",
        source_name="lecture_03.mp4",
        duration=3 * 3600 + 12 * 60,
        abstract=(
            "Лекция посвящена признакам сходимости числовых рядов и переходу "
            "к матричной записи метода наименьших квадратов. Разбирается "
            "нормальное уравнение $X^\\top X \\beta = X^\\top y$."
        ),
        outline=["Частичные суммы", "Признаки сходимости", "МНК в матричном виде"],
        sections=[
            Section(
                index=1,
                start=0.0,
                end=1830.0,
                slide_indices=[1],
                transcript_text="…",
                title="Сходимость числовых рядов",
                body_md=BODY_1,
            ),
            Section(
                index=2,
                start=1830.0,
                end=11520.0,
                slide_indices=[1],
                transcript_text="…",
                title="Метод наименьших квадратов",
                body_md=BODY_2,
            ),
        ],
        glossary=[
            ("Частичная сумма", "сумма первых $N$ членов ряда"),
            ("Нормальное уравнение", "система $X^\\top X\\beta = X^\\top y$"),
        ],
        slides=[
            Slide(
                index=1,
                image=str(slide_image),
                occurrences=[(0.0, 1830.0), (5400.0, 5600.0)],
                ocr_text="Числовые ряды. Критерий сходимости",
                phash="abcd",
            )
        ],
        key_formulas=[r"\sum_{n=1}^{\infty} a_n = \lim_{N \to \infty} \sum_{n=1}^{N} a_n"],
    )
