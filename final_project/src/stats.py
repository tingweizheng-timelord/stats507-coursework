"""

Estimators shared by the analysis: OLS with HC3, design-weighted OLS, and a
prediction-powered (PPI / design-based supervised learning) correction.

Notation. Population U (eligible reviews). x_i = regressors built from TRUE complaint
labels z_i; x_hat_i = the same regressors built from classifier predictions z_hat_i.
Target theta* solves E_U[x (y - x' theta)] = 0 (population OLS on true labels).

Naive estimator: replace x by x_hat everywhere -> biased when the classifier errs.
Prediction-powered estimator (Angelopoulos et al., 2023; Egami et al., 2023):
    0 = (1/N) sum_{i in S} w_i x_hat_i (y_i - x_hat_i' theta)                   (large sample S)
      + (1/N) sum_{j in T} v_j [x_j (y_j - x_j' theta) - x_hat_j (y_j - x_hat_j' theta)]  (labelled T)
S and T are independent stratified samples with inverse-probability weights w, v. The
second term is an unbiased estimate of the bias of the first, so theta_PP is consistent
for theta* whatever the classifier's error pattern, and its variance adds both samples'.

"""

import numpy as np
import pandas as pd
import statsmodels.api as sm

def ols_hc3(y, X):
    # Unweighted OLS with HC3 robust covariance (statsmodels).
    return sm.OLS(np.asarray(y, float), np.asarray(X, float)).fit(cov_type="HC3")

def _strat_var(G, strata, weights, N):
    # Variance of (1/N) sum_i w_i G_i for a stratified sample (with-replacement approx).
    V = np.zeros((G.shape[1], G.shape[1]))
    for h in np.unique(strata):
        m = strata == h
        n_h = m.sum()
        if n_h < 2:
            continue
        Wg = G[m] * weights[m, None]
        V += n_h * np.cov(Wg, rowvar=False, ddof=1) / N**2
    return V

def weighted_ols(y, X, weights, strata):
    # Design-weighted OLS with stratified sandwich variance.
    y, X, w = np.asarray(y, float), np.asarray(X, float), np.asarray(weights, float)
    N = w.sum()
    A = (X * w[:, None]).T @ X / N
    b = (X * w[:, None]).T @ y / N
    theta = np.linalg.solve(A, b)
    G = X * (y - X @ theta)[:, None]
    Ainv = np.linalg.inv(A)
    cov = Ainv @ _strat_var(G, np.asarray(strata), w, N) @ Ainv.T
    return theta, cov

def ppi_ols(yS, XhS, wS, strataS, yT, XT, XhT, vT, strataT, N=None):
    # Prediction-powered OLS combining a large predicted sample S and a labelled sample T.
    yS, XhS, wS = np.asarray(yS, float), np.asarray(XhS, float), np.asarray(wS, float)
    yT, XT, XhT, vT = np.asarray(yT, float), np.asarray(XT, float), np.asarray(XhT, float), np.asarray(vT, float)
    N = N or wS.sum()
    A = ((XhS * wS[:, None]).T @ XhS + (XT * vT[:, None]).T @ XT - (XhT * vT[:, None]).T @ XhT) / N
    b = ((XhS * wS[:, None]).T @ yS + (XT * vT[:, None]).T @ yT - (XhT * vT[:, None]).T @ yT) / N
    theta = np.linalg.solve(A, b)
    gS = XhS * (yS - XhS @ theta)[:, None]
    dT = XT * (yT - XT @ theta)[:, None] - XhT * (yT - XhT @ theta)[:, None]
    V = _strat_var(gS, np.asarray(strataS), wS, N) + _strat_var(dT, np.asarray(strataT), vT, N)
    Ainv = np.linalg.inv(A)
    return theta, Ainv @ V @ Ainv.T

def ppi_mean(zS, wS, strataS, zT, zhT, vT, strataT, N=None):
    # Prediction-powered prevalence: classifier mean on S plus a labelled-sample rectifier.
    zS, wS = np.asarray(zS, float), np.asarray(wS, float)
    N = N or wS.sum()
    est = (wS * zS).sum() / N + (np.asarray(vT) * (np.asarray(zT) - np.asarray(zhT))).sum() / N
    vS = _strat_var(zS[:, None], np.asarray(strataS), wS, N)[0, 0]
    vR = _strat_var((np.asarray(zT, float) - np.asarray(zhT, float))[:, None], np.asarray(strataT),
                    np.asarray(vT, float), N)[0, 0]
    return est, np.sqrt(vS + vR)

def ci(est, se, z=1.959964):
    return est - z * se, est + z * se
