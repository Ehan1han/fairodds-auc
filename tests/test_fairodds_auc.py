import numpy as np

from fairodds_auc import fair_odds_auc, equalized_odds_gap


def test_zero_geo_recovers_auc():
	# Perfect separation and each group has both classes -> EO = 0
	y_true = np.array([0, 1, 0, 1])
	y_score = np.array([0.1, 0.9, 0.2, 0.8])
	race = np.array(["A", "B", "B", "A"])  # each race has one 0 and one 1
	sex = np.array(["F", "F", "M", "M"])   # each sex has one 0 and one 1

	s = fair_odds_auc(
		y_true=y_true,
		y_score=y_score,
		sensitive_features={"race": race, "sex": sex},
		lambda_=1.0,
	)
	# GEO==0 so equals AUROC == 1
	assert np.isclose(s, 1.0)


def test_lambda_monotonicity():
	y_true = np.array([0, 1, 0, 1, 0, 1])
	# Scores give some EO disparity at threshold 0.5
	y_score = np.array([0.2, 0.9, 0.4, 0.7, 0.45, 0.55])
	race = np.array(["A", "A", "B", "B", "A", "B"])  
	sex = np.array(["F", "M", "F", "M", "F", "M"])   

	s0 = fair_odds_auc(y_true=y_true, y_score=y_score, sensitive_features={"race": race, "sex": sex}, lambda_=0.0)
	s1 = fair_odds_auc(y_true=y_true, y_score=y_score, sensitive_features={"race": race, "sex": sex}, lambda_=1.0)
	s2 = fair_odds_auc(y_true=y_true, y_score=y_score, sensitive_features={"race": race, "sex": sex}, lambda_=2.0)

	assert 0.0 <= s2 <= s1 <= s0 <= 1.0


def test_single_attribute_eo_gap_bounds():
	y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1])
	y_pred = np.array([0, 1, 0, 1, 0, 1, 0, 1])
	group = np.array(["X", "X", "Y", "Y", "Z", "Z", "Z", "Z"])  # 3 groups

	gap = equalized_odds_gap(y_true, y_pred, group, agg="mean")
	assert 0.0 <= gap <= 1.0
