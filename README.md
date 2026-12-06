# project2-visualization

Use Matplotlib to show what fitted classifiers predict on the Iris dataset. The supplied `main.py` prepares the data, fits the models and calls the plotting functions. Complete the four required functions in `tasks.py`, then add an explained extension of your choice.


| Section | Lecture pages |
| --- | --- |
| Task #1 · Compare classifiers | 43–49 |
| Task #2 · Draw a 3D boundary | 50–52 |
| Task #3 · Draw 3D probabilities | 53; page 54 shows an optional overlay |
| Task #4 · Explain an extension | 55–57; page 54 gives another extension example |
| Checks and submission | 58 |

## Reproduce the results

From the project directory, run the following in a Python environment with the dependencies in `requirements.txt` installed:

```bash
python main.py --completed
```

The command uses scikit-learn's Iris data, prints both validation accuracies and saves the six core figures plus one extension figure under `outputs/`. Use `--out DIRECTORY` to change the output location. The Chinese figure labels require a system font such as Noto Sans CJK SC.

## Task #1

Compare **at least two classifiers** for three species using two features. The starter supplies logistic regression and random forest. Keep the same training/validation split, feature coordinates and plotting limits when comparing them.

The inputs are petal length `x₃` and petal width `x₄`, in centimeters. `X[:, 0]` contains petal length and `X[:, 1]` contains petal width. The supplied stratified split uses 105 training rows and 45 validation rows. The scaler is fitted to the training rows and reused for validation and probe coordinates.

Complete these functions in `tasks.py`.

- `plot_regions(ax, xx, yy, region, X, y)` draws the predicted class regions and the observed flowers.
- `plot_probabilities(axes, xx, yy, probabilities, class_names)` draws one probability panel per species, with a common 0–1 scale and meaningful colorbars.

With the supplied pair of classifiers, the outputs are `outputs/logistic_regions.png`, `outputs/logistic_probabilities.png`, `outputs/forest_regions.png` and `outputs/forest_probabilities.png`. Compare both the visible prediction patterns and the validation results. Match probability columns to species using the model's class order.

[Open tasks.py](tasks.py)

## Task #2

Draw a 3D view of the binary classifier's decision boundary. Complete `plot_boundary_3d(ax, model, X, y)` with the observed flowers and the plane where `P(virginica) = 0.5`.

The feature order is sepal width `x₂`, petal length `x₃`, then petal width `x₄`, all in centimeters. The supplied binary model uses versicolor and virginica and is fitted to all 100 non-setosa flowers in raw units. Explain its geometry with these same three feature axes. Describe these outputs as views of the fitted model’s geometry.

The output is `outputs/boundary_3d.png`.

[Open tasks.py](tasks.py)

## Task #3

Show how the same binary classifier's probability changes throughout the three-feature space. Complete `plot_probability_3d(ax, model, X, y)`.

A colored 3D probe grid is one valid approach. Color each probe by a named species probability, label all three feature axes and use a fixed 0–1 probability scale. Probability slices may accompany the required 3D view. The binary model's `classes_` is `[1, 2]`, corresponding to versicolor and virginica, so read its probability columns in that order.

The output is `outputs/probability_3d.png`. Page 54 demonstrates an optional overlay combining the decision plane and probability probes.

[Open tasks.py](tasks.py) · [Read the supplied model and data pipeline](main.py)

## Task #4

Add an explained extension that helps the reader answer a question about the classifier. Examples include combining the 3D boundary and probability view, or replaying saved classifier states as an animation.

The extension in this project saves `outputs/probability_slices.png`. It fixes sepal width at the 10th, 50th and 90th percentiles of the binary sample (2.49, 2.90 and 3.21 cm). The three panels use the same petal axes and 0–1 color scale. Their dashed lines mark where the predicted probability of virginica is 0.5. At a petal length of 5.00 cm, the corresponding petal widths are approximately 1.44, 1.54 and 1.62 cm.

`draw_frame(ax, state, grid, shape, X, y)` is an optional hook for a saved-state extension. Choose the functions and output filenames appropriate to your own extension. Include its output and explain what you implemented and what it makes visible.

Include your extension output alongside the six core figures and identify your contribution in the report.


[Open tasks.py](tasks.py)

## Report and submission

Submit your implementation, the figures for Tasks #1–3, the output for Task #4 and a report connecting your explanations to those figures.

A strong report explains the axes, units and colors, states the evaluation setup, compares the classifiers, discusses an overlap or error, explains the 3D views and identifies the student's contribution. A synthetic probe is a chosen model input. The 3D model uses all 100 binary samples for fitting, while the 2D comparison evaluates the held-out 45 flowers.

Assessment remains **code 30 + report 70**, with the agreed interview factor.
