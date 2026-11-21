"""Generate the stroke-risk dataset as CSV files, one per note mode."""
from stroke_risk import DatasetGenerator, StrokeRiskConfig

for mode in ["template", "semi_structured", "hard"]:
    cfg = StrokeRiskConfig.from_preset("balanced", n_patients=5000, template_complexity=mode, seed=0)
    df = DatasetGenerator(cfg).generate()
    df.to_csv(f"stroke_risk_{mode}.csv", index=False)
    print(mode, df.shape)
