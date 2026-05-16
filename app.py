"""
StudyOS ML Engine
8 ML Models · 30+ Parameters · scikit-learn + numpy
"""
from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

@app.route('/')
def health():
    return jsonify({"status": "ok", "models": 8, "parameters": "30+"})

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        data = request.get_json()
        scores = data.get('scores', [])
        current = data.get('current', {})
        target = data.get('target', 90)
        subj = current.get('subject', '')
        subj_scores = [s for s in scores if s['subject'] == subj]
        pcts = [s['pct'] for s in subj_scores]

        report = {
            "linear": do_linear(pcts),
            "polynomial": do_polynomial(pcts),
            "logistic": do_logistic(pcts, target),
            "statistics": do_stats(pcts, current['pct'], scores, subj),
            "clustering": do_clustering(scores),
            "momentum": do_momentum(pcts),
            "risk": do_risk(pcts, current['pct']),
            "spaced_rep": do_spaced_rep(current['pct'], current.get('weak', [])),
            "recommendations": []
        }
        report["recommendations"] = build_recs(report, current, scores, target)
        return jsonify({"status": "ok", "report": report})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


def do_linear(pcts):
    """Model 1: OLS Linear Regression"""
    r = {"available": False, "model": "Ordinary Least Squares"}
    if len(pcts) < 2: return r
    X = np.arange(len(pcts)).reshape(-1, 1)
    y = np.array(pcts)
    m = LinearRegression().fit(X, y)
    slope = round(float(m.coef_[0]), 3)
    intercept = round(float(m.intercept_), 2)
    r2 = round(float(m.score(X, y)), 4)
    pn = int(np.clip(m.predict([[len(pcts)]])[0], 0, 100))
    p5 = int(np.clip(m.predict([[len(pcts)+4]])[0], 0, 100))
    p10 = int(np.clip(m.predict([[len(pcts)+9]])[0], 0, 100))
    residuals = y - m.predict(X)
    rmse = round(float(np.sqrt(np.mean(residuals**2))), 2)
    mae = round(float(np.mean(np.abs(residuals))), 2)
    ci95 = round(1.96 * rmse, 1)
    accel = None
    if len(pcts) >= 4:
        mid = len(pcts)//2
        s1 = float(LinearRegression().fit(np.arange(mid).reshape(-1,1), pcts[:mid]).coef_[0])
        s2 = float(LinearRegression().fit(np.arange(len(pcts)-mid).reshape(-1,1), pcts[mid:]).coef_[0])
        a = round(s2 - s1, 2)
        if abs(a) > 0.3: accel = {"value": a, "label": "accelerating" if a > 0 else "decelerating"}
    trend = "improving" if slope > 0.5 else ("declining" if slope < -0.5 else "stable")
    conf = "high" if r2 > 0.7 else ("moderate" if r2 > 0.4 else "low")
    r.update({"available": True, "equation": f"y = {slope}x + {intercept}", "slope": slope,
              "intercept": intercept, "r_squared": r2, "rmse": rmse, "mae": mae,
              "trend": trend, "confidence": conf, "predicted_next": pn,
              "predicted_5": p5, "predicted_10": p10, "confidence_interval_95": f"+/-{ci95}",
              "n": len(pcts), "acceleration": accel})
    return r


def do_polynomial(pcts):
    """Model 2: Polynomial Regression (degree 2 + 3)"""
    r = {"available": False, "model": "Polynomial Curve Fitting"}
    if len(pcts) < 4: return r
    X = np.arange(len(pcts)).reshape(-1, 1)
    y = np.array(pcts)
    results = []
    for deg in [2, 3]:
        if len(pcts) <= deg + 1: continue
        Xp = PolynomialFeatures(degree=deg).fit_transform(X)
        m = LinearRegression().fit(Xp, y)
        r2 = round(float(m.score(Xp, y)), 4)
        nX = PolynomialFeatures(degree=deg).fit_transform([[len(pcts)]])
        pn = int(np.clip(m.predict(nX)[0], 0, 100))
        results.append({"degree": deg, "r_squared": r2, "predicted_next": pn})
    lin_r2 = round(float(LinearRegression().fit(X, y).score(X, y)), 4)
    best = max(results, key=lambda x: x['r_squared']) if results else None
    r.update({"available": True, "degrees": results, "linear_r2": lin_r2,
              "best_degree": best['degree'] if best else 1,
              "best_r2": best['r_squared'] if best else lin_r2,
              "is_nonlinear": best and best['r_squared'] > lin_r2 + 0.03,
              "predicted_next": best['predicted_next'] if best else pcts[-1]})
    return r


def do_logistic(pcts, target):
    """Model 3: Logistic Regression Classification"""
    r = {"available": False, "model": "Logistic Classification", "target": target}
    if len(pcts) < 3: return r
    X = np.arange(len(pcts)).reshape(-1, 1)
    thresholds = {"target": target, "pass": 60, "excellent": 90, "distinction": 95}
    probs = {}
    for name, thresh in thresholds.items():
        y_bin = np.array([1 if p >= thresh else 0 for p in pcts])
        try:
            if len(set(y_bin)) >= 2:
                m = LogisticRegression(random_state=42, max_iter=1000).fit(X, y_bin)
                prob = round(float(m.predict_proba([[len(pcts)]])[0][1]) * 100, 1)
            else:
                prob = 95.0 if y_bin[-1] == 1 else 5.0
        except:
            prob = round(sum(y_bin) / len(y_bin) * 100, 1)
        probs[name] = prob
    tests_to = None
    if len(pcts) >= 2:
        sl = float(LinearRegression().fit(np.arange(len(pcts)).reshape(-1,1), pcts).coef_[0])
        if sl > 0.3:
            needed = max(0, int(np.ceil((target - pcts[-1]) / sl)))
            if needed < 100: tests_to = needed
    r.update({"available": True, "probabilities": probs, "tests_to_target": tests_to})
    return r


def do_stats(pcts, current, all_scores, subj):
    """Model 4: Comprehensive Statistical Analysis"""
    if not pcts: return {"available": False}
    a = np.array(pcts)
    n = len(a)
    mean = round(float(np.mean(a)), 2)
    median = round(float(np.median(a)), 1)
    std = round(float(np.std(a, ddof=1)), 2) if n > 1 else 0
    var = round(float(np.var(a, ddof=1)), 2) if n > 1 else 0
    cv = round(std / mean * 100, 1) if mean > 0 else 0
    best, worst = int(np.max(a)), int(np.min(a))
    rng = best - worst
    q1 = round(float(np.percentile(a, 25)), 1) if n >= 4 else worst
    q3 = round(float(np.percentile(a, 75)), 1) if n >= 4 else best
    iqr = round(q3 - q1, 1)
    skew = round(float(3 * (mean - median) / std), 2) if std > 0 else 0
    z = round((current - mean) / std, 2) if std > 0 else 0
    pctl = round(float(np.sum(a <= current) / n * 100), 0)
    ma3 = round(float(np.mean(a[-3:])), 1) if n >= 3 else mean
    ma5 = round(float(np.mean(a[-5:])), 1) if n >= 5 else mean
    ema = float(pcts[0])
    for p in pcts[1:]: ema = 0.3 * p + 0.7 * ema
    ema = round(ema, 1)
    consistency = "very consistent" if std < 5 else ("consistent" if std < 10 else ("variable" if std < 18 else "highly variable"))
    streak = 0
    for i in range(len(pcts)-1, 0, -1):
        if pcts[i] >= pcts[i-1]: streak += 1
        else: break
    subs = list(set(s['subject'] for s in all_scores))
    ranking = []
    for s in subs:
        ss = [x['pct'] for x in all_scores if x['subject'] == s]
        ranking.append({"subject": s, "avg": round(sum(ss)/len(ss), 1), "count": len(ss)})
    ranking.sort(key=lambda x: x['avg'], reverse=True)
    rank = next((i+1 for i, s in enumerate(ranking) if s['subject'] == subj), 1)
    return {"available": True, "n": n, "mean": mean, "median": median, "std_dev": std,
            "variance": var, "cv": cv, "best": best, "worst": worst, "range": rng,
            "q1": q1, "q3": q3, "iqr": iqr, "skewness": skew, "z_score": z,
            "percentile": pctl, "ma3": ma3, "ma5": ma5, "ema": ema,
            "consistency": consistency, "improvement_streak": streak,
            "ranking": ranking, "rank": rank, "total_subjects": len(subs)}


def do_clustering(all_scores):
    """Model 5: K-Means Subject Clustering"""
    r = {"available": False, "model": "K-Means Clustering"}
    subs = list(set(s['subject'] for s in all_scores))
    if len(subs) < 2: return r
    feats, labels = [], []
    for s in subs:
        ss = [x['pct'] for x in all_scores if x['subject'] == s]
        if not ss: continue
        mn = np.mean(ss)
        sd = np.std(ss) if len(ss) > 1 else 0
        sl = float(LinearRegression().fit(np.arange(len(ss)).reshape(-1,1), ss).coef_[0]) if len(ss) >= 2 else 0
        feats.append([mn, sd, len(ss), sl])
        labels.append(s)
    if len(feats) < 2: return r
    X = StandardScaler().fit_transform(feats)
    k = min(3, len(feats))
    cl = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)
    cm = {}
    for i, lb in enumerate(labels):
        c = int(cl[i])
        cm.setdefault(c, []).append(feats[i][0])
    sc = sorted(cm.keys(), key=lambda c: np.mean(cm[c]))
    nm = ["Needs Attention", "On Track", "Mastered"]
    lm = {c: nm[min(i, len(nm)-1)] for i, c in enumerate(sc)}
    items = [{"subject": labels[i], "cluster": lm[int(cl[i])], "mean": round(feats[i][0],1),
              "std": round(feats[i][1],1), "trend": round(feats[i][3],2)} for i in range(len(labels))]
    r.update({"available": True, "n_clusters": k, "subjects": items})
    return r


def do_momentum(pcts):
    """Model 6: Momentum & Velocity Analysis"""
    r = {"available": False, "model": "Momentum Analysis"}
    if len(pcts) < 3: return r
    velocities = [pcts[i] - pcts[i-1] for i in range(1, len(pcts))]
    avg_vel = round(sum(velocities) / len(velocities), 2)
    recent_vel = round(sum(velocities[-3:]) / min(3, len(velocities)), 2)
    accelerations = [velocities[i] - velocities[i-1] for i in range(1, len(velocities))] if len(velocities) >= 2 else [0]
    avg_accel = round(sum(accelerations) / len(accelerations), 2)
    max_gain = max(velocities)
    max_drop = min(velocities)
    volatility = round(float(np.std(velocities)), 2)
    perf_index = round(avg_vel * 10 + recent_vel * 5 - volatility * 2, 1)
    r.update({"available": True, "avg_velocity": avg_vel, "recent_velocity": recent_vel,
              "avg_acceleration": avg_accel, "max_gain": max_gain, "max_drop": max_drop,
              "volatility": volatility, "performance_index": perf_index,
              "momentum": "positive" if recent_vel > 1 else ("negative" if recent_vel < -1 else "neutral")})
    return r


def do_risk(pcts, current):
    """Model 7: Risk Assessment"""
    r = {"available": False, "model": "Risk Assessment"}
    if len(pcts) < 3: return r
    a = np.array(pcts)
    mean, std = float(np.mean(a)), float(np.std(a, ddof=1))
    drop_prob = round(float(np.sum(a < 60) / len(a) * 100), 1) if std > 0 else 0
    below_avg_prob = round(float(np.sum(a < mean) / len(a) * 100), 1)
    worst_case = max(0, round(mean - 2 * std, 0))
    best_case = min(100, round(mean + 2 * std, 0))
    decline_streak = 0
    for i in range(len(pcts)-1, 0, -1):
        if pcts[i] < pcts[i-1]: decline_streak += 1
        else: break
    if std < 5: risk = "low"
    elif std < 12: risk = "moderate"
    elif std < 20: risk = "high"
    else: risk = "critical"
    if decline_streak >= 3: risk = "critical"
    r.update({"available": True, "risk_level": risk, "fail_probability": drop_prob,
              "below_avg_probability": below_avg_prob, "worst_case_2sd": int(worst_case),
              "best_case_2sd": int(best_case), "decline_streak": decline_streak,
              "stability_score": round(100 - std * 2 - decline_streak * 5, 1)})
    return r


def do_spaced_rep(pct, weak):
    """Model 8: SM-2 Spaced Repetition"""
    ease = max(1.3, 1.3 + (pct - 50) * 0.02)
    base = 3 if pct >= 80 else (2 if pct >= 60 else 1)
    intervals = []
    c = base
    for _ in range(6):
        intervals.append(round(c))
        c *= ease
    return {"ease_factor": round(ease, 2), "intervals_days": intervals, "weak_areas": weak}


def build_recs(report, current, all_scores, target):
    recs = []
    pct, subj = current['pct'], current['subject']
    lr = report.get('linear', {})
    if lr.get('available'):
        if lr['trend'] == 'declining':
            recs.append({"priority": "high", "text": f"Scores declining at {lr['slope']} pts/test. Change your study approach for {subj}.", "source": "Trend Prediction"})
        if lr.get('acceleration', {}) and isinstance(lr['acceleration'], dict):
            if lr['acceleration']['label'] == 'decelerating':
                recs.append({"priority": "medium", "text": "Learning rate is slowing. Introduce new techniques to break through the plateau.", "source": "Learning Velocity"})
        if lr['confidence'] == 'low' and lr['n'] >= 4:
            recs.append({"priority": "medium", "text": f"Low prediction confidence (R2={lr['r_squared']}). Your scores are scattered — build a consistent study routine.", "source": "Model Confidence"})
    lo = report.get('logistic', {})
    if lo.get('available'):
        pt = lo['probabilities'].get('target', 0)
        if pt < 35:
            recs.append({"priority": "high", "text": f"Only {pt}% chance of reaching {target}%. Significant effort increase needed.", "source": "Target Probability"})
        elif pt > 80:
            recs.append({"priority": "low", "text": f"{pt}% probability of reaching {target}%. You are on track.", "source": "Target Probability"})
        if lo.get('tests_to_target') is not None:
            recs.append({"priority": "info", "text": f"At current pace, ~{lo['tests_to_target']} more tests to consistently hit {target}%.", "source": "Projection Model"})
    st = report.get('statistics', {})
    if st.get('available'):
        if st['std_dev'] > 15:
            recs.append({"priority": "medium", "text": f"High variance (std dev {st['std_dev']}). Consistent daily study beats irregular cramming.", "source": "Variance Analysis"})
        if st['z_score'] < -1.5:
            recs.append({"priority": "high", "text": f"This score is a statistical outlier ({st['z_score']} sigma below avg). Investigate what went wrong.", "source": "Outlier Detection"})
        if st['rank'] == st['total_subjects'] and st['total_subjects'] > 1:
            recs.append({"priority": "high", "text": f"{subj} is your weakest subject. Extra study here yields the biggest overall improvement.", "source": "Subject Ranking"})
        if st['skewness'] < -0.5:
            recs.append({"priority": "info", "text": "Scores skew low — you have occasional high scores but more frequent low ones. Work on baseline consistency.", "source": "Distribution Shape"})
    mm = report.get('momentum', {})
    if mm.get('available'):
        if mm['momentum'] == 'negative':
            recs.append({"priority": "high", "text": f"Negative momentum (recent velocity: {mm['recent_velocity']} pts/test). Reverse the trend now.", "source": "Momentum Tracker"})
        if mm['volatility'] > 10:
            recs.append({"priority": "medium", "text": f"High score volatility ({mm['volatility']}). Stabilize with routine practice.", "source": "Volatility Index"})
    rk = report.get('risk', {})
    if rk.get('available'):
        if rk['risk_level'] in ('high', 'critical'):
            recs.append({"priority": "high", "text": f"Risk level: {rk['risk_level']}. Stability score: {rk['stability_score']}/100. Focus on fundamentals.", "source": "Risk Engine"})
        if rk['decline_streak'] >= 3:
            recs.append({"priority": "high", "text": f"{rk['decline_streak']} consecutive score drops detected. Immediate intervention needed.", "source": "Streak Detection"})
    cl = report.get('clustering', {})
    if cl.get('available'):
        sc = next((s for s in cl['subjects'] if s['subject'] == subj), None)
        if sc and sc['cluster'] == 'Needs Attention':
            recs.append({"priority": "high", "text": f"{subj} classified as 'Needs Attention' based on performance pattern analysis.", "source": "Subject Classification"})
    if current.get('weak'):
        sr = report.get('spaced_rep', {})
        iv = sr.get('intervals_days', [1,2,4,8])
        recs.append({"priority": "medium", "text": f"Review {', '.join(current['weak'])} on days: {', '.join(str(d) for d in iv[:4])}.", "source": "Review Optimizer"})
    if not recs:
        recs.append({"priority": "info", "text": "Keep logging scores. More data points = more accurate predictions.", "source": "System"})
    return recs


if __name__ == '__main__':
    import os
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)), debug=False)


@app.route('/practice', methods=['POST'])
def practice():
    """Generate practice questions using algorithmic templates with randomized values."""
    try:
        data = request.get_json()
        subj = data.get('subject', '')
        level = data.get('level', '10')
        topic = data.get('topic', '')
        diff = data.get('difficulty', 'medium')
        weak = data.get('weak_areas', [])

        questions = generate_questions(subj, level, topic, diff, weak)
        refs = get_references(subj)
        return jsonify({"status": "ok", "questions": questions, "references": refs})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


def generate_questions(subj, level, topic, diff, weak):
    import random
    questions = []

    if subj == 'Mathematics':
        templates = [
            lambda: _math_linear(diff),
            lambda: _math_quadratic(diff),
            lambda: _math_geometry(diff),
            lambda: _math_stats(diff),
            lambda: _math_calculus(diff),
            lambda: _math_series(diff),
        ]
    elif subj == 'Physics':
        templates = [
            lambda: _phys_kinematics(diff),
            lambda: _phys_forces(diff),
            lambda: _phys_energy(diff),
            lambda: _phys_waves(diff),
            lambda: _phys_circuits(diff),
        ]
    elif subj == 'Chemistry':
        templates = [
            lambda: _chem_moles(diff),
            lambda: _chem_ph(diff),
            lambda: _chem_bonding(diff),
            lambda: _chem_balance(diff),
        ]
    elif subj == 'Biology':
        templates = [
            lambda: _bio_cell(diff),
            lambda: _bio_genetics(diff),
            lambda: _bio_ecology(diff),
        ]
    elif subj == 'Computer Science':
        templates = [
            lambda: _cs_algo(diff),
            lambda: _cs_data(diff),
            lambda: _cs_complexity(diff),
        ]
    else:
        templates = [lambda: _general_q(subj, diff)]

    random.shuffle(templates)
    for fn in templates[:5]:
        try:
            q = fn()
            if q:
                questions.append(q)
        except:
            pass

    if len(questions) < 3:
        for fn in templates:
            try:
                q = fn()
                if q and q not in questions:
                    questions.append(q)
            except:
                pass
            if len(questions) >= 5:
                break

    return questions[:5]


def _math_linear(d):
    import random
    a, b, c = random.randint(2,9), random.randint(1,15), random.randint(10,50)
    x = round((c - b) / a, 2)
    return {"q": f"Solve for x: {a}x + {b} = {c}", "a": f"x = ({c} - {b}) / {a} = {x}", "topic": "Linear Equations", "difficulty": d}

def _math_quadratic(d):
    import random
    r1, r2 = random.randint(1,8), random.randint(1,8)
    b, c = -(r1+r2), r1*r2
    return {"q": f"Solve: x^2 {'+' if b>=0 else ''}{b}x {'+' if c>=0 else ''}{c} = 0", "a": f"x = {r1} or x = {r2} (factors: (x-{r1})(x-{r2}) = 0)", "topic": "Quadratic Equations", "difficulty": d}

def _math_geometry(d):
    import random
    r = random.randint(3,15)
    area = round(3.14159 * r * r, 2)
    return {"q": f"Find the area of a circle with radius {r} cm.", "a": f"A = pi * {r}^2 = {area} sq cm", "topic": "Geometry", "difficulty": d}

def _math_stats(d):
    import random
    nums = sorted(random.sample(range(5,50), 5))
    mean = round(sum(nums)/len(nums), 1)
    return {"q": f"Find the mean of: {', '.join(map(str, nums))}", "a": f"Mean = ({' + '.join(map(str, nums))}) / 5 = {mean}", "topic": "Statistics", "difficulty": d}

def _math_calculus(d):
    import random
    a, n = random.randint(2,8), random.randint(2,5)
    return {"q": f"Find dy/dx if y = {a}x^{n}", "a": f"dy/dx = {a*n}x^{n-1}", "topic": "Calculus", "difficulty": d}

def _math_series(d):
    import random
    a1, d_val, n = random.randint(2,10), random.randint(2,6), random.randint(8,15)
    an = a1 + (n-1)*d_val
    s = n * (a1 + an) // 2
    return {"q": f"Find the sum of {n} terms of AP: {a1}, {a1+d_val}, {a1+2*d_val}, ...", "a": f"Last term = {an}, Sum = {n}({a1}+{an})/2 = {s}", "topic": "Arithmetic Series", "difficulty": d}

def _phys_kinematics(d):
    import random
    v, t = random.randint(10,40), random.randint(2,8)
    dist = v * t
    return {"q": f"An object moves at {v} m/s for {t} seconds. Find the distance.", "a": f"d = v * t = {v} * {t} = {dist} m", "topic": "Kinematics", "difficulty": d}

def _phys_forces(d):
    import random
    m, a = random.randint(2,20), random.randint(2,10)
    f = m * a
    return {"q": f"Find the force on a {m} kg object with acceleration {a} m/s^2.", "a": f"F = ma = {m} * {a} = {f} N", "topic": "Newton's Laws", "difficulty": d}

def _phys_energy(d):
    import random
    m, v = random.randint(2,10), random.randint(3,12)
    ke = round(0.5 * m * v * v, 1)
    return {"q": f"Calculate kinetic energy: mass = {m} kg, velocity = {v} m/s.", "a": f"KE = 0.5 * {m} * {v}^2 = {ke} J", "topic": "Energy", "difficulty": d}

def _phys_waves(d):
    import random
    f, v = random.randint(200,800), random.randint(300,400)
    lam = round(v/f, 3)
    return {"q": f"Find wavelength: frequency = {f} Hz, speed = {v} m/s.", "a": f"lambda = v/f = {v}/{f} = {lam} m", "topic": "Waves", "difficulty": d}

def _phys_circuits(d):
    import random
    v, i = random.randint(6,24), round(random.uniform(0.2, 3.0), 1)
    r = round(v/i, 1)
    return {"q": f"Find resistance: V = {v}V, I = {i}A.", "a": f"R = V/I = {v}/{i} = {r} ohms", "topic": "Circuits", "difficulty": d}

def _chem_moles(d):
    import random
    mass, mw = random.randint(5,50), random.choice([18, 40, 44, 58, 98, 180])
    names = {18:'H2O', 40:'NaOH', 44:'CO2', 58:'NaCl', 98:'H2SO4', 180:'C6H12O6'}
    moles = round(mass/mw, 3)
    return {"q": f"Calculate moles of {names[mw]} if mass = {mass}g (MW = {mw}).", "a": f"n = mass/MW = {mass}/{mw} = {moles} mol", "topic": "Stoichiometry", "difficulty": d}

def _chem_ph(d):
    import random
    exp = random.randint(1,5)
    conc = 10**(-exp)
    return {"q": f"What is the pH of a {conc} M HCl solution?", "a": f"pH = -log({conc}) = {exp}", "topic": "Acids & Bases", "difficulty": d}

def _chem_bonding(d):
    import random
    pairs = [("NaCl","ionic"),("H2O","covalent"),("CO2","covalent"),("MgO","ionic"),("CH4","covalent"),("KBr","ionic")]
    compound, bond = random.choice(pairs)
    return {"q": f"What type of bonding is present in {compound}?", "a": f"{compound} has {bond} bonding.", "topic": "Chemical Bonding", "difficulty": d}

def _chem_balance(d):
    import random
    eqs = [
        ("Fe + O2 -> Fe2O3", "4Fe + 3O2 -> 2Fe2O3"),
        ("H2 + O2 -> H2O", "2H2 + O2 -> 2H2O"),
        ("N2 + H2 -> NH3", "N2 + 3H2 -> 2NH3"),
        ("C3H8 + O2 -> CO2 + H2O", "C3H8 + 5O2 -> 3CO2 + 4H2O"),
    ]
    q, a = random.choice(eqs)
    return {"q": f"Balance: {q}", "a": a, "topic": "Balancing Equations", "difficulty": d}

def _bio_cell(d):
    import random
    qs = [
        ("What is the function of mitochondria?", "Mitochondria are the site of cellular respiration, producing ATP (energy) from glucose and oxygen."),
        ("What is the difference between prokaryotic and eukaryotic cells?", "Prokaryotic cells lack a nucleus and membrane-bound organelles. Eukaryotic cells have both."),
        ("What is the role of ribosomes?", "Ribosomes synthesize proteins by translating mRNA into amino acid chains."),
        ("What is osmosis?", "Osmosis is the diffusion of water across a semipermeable membrane from low solute to high solute concentration."),
    ]
    q, a = random.choice(qs)
    return {"q": q, "a": a, "topic": "Cell Biology", "difficulty": d}

def _bio_genetics(d):
    import random
    qs = [
        ("What is a genotype vs phenotype?", "Genotype is the genetic makeup (alleles). Phenotype is the observable physical trait expressed."),
        ("In a Punnett square, cross Aa x Aa. What ratio of phenotypes results?", "3:1 ratio (3 dominant : 1 recessive). Genotype ratio: 1AA : 2Aa : 1aa."),
        ("What is DNA replication?", "The process where DNA makes an identical copy of itself. Enzyme helicase unwinds, DNA polymerase builds new strands."),
    ]
    q, a = random.choice(qs)
    return {"q": q, "a": a, "topic": "Genetics", "difficulty": d}

def _bio_ecology(d):
    import random
    qs = [
        ("What is the difference between a food chain and a food web?", "A food chain is a single linear pathway of energy. A food web is multiple interconnected food chains in an ecosystem."),
        ("Define carrying capacity.", "The maximum population size an environment can sustain indefinitely given available resources."),
    ]
    q, a = random.choice(qs)
    return {"q": q, "a": a, "topic": "Ecology", "difficulty": d}

def _cs_algo(d):
    import random
    qs = [
        ("What is the time complexity of binary search?", "O(log n) - it halves the search space each step."),
        ("Explain the difference between BFS and DFS.", "BFS explores level by level using a queue. DFS explores as deep as possible first using a stack/recursion."),
        ("What is a hash table collision?", "When two different keys produce the same hash index. Resolved via chaining or open addressing."),
    ]
    q, a = random.choice(qs)
    return {"q": q, "a": a, "topic": "Algorithms", "difficulty": d}

def _cs_data(d):
    import random
    qs = [
        ("What is the difference between an array and a linked list?", "Arrays have O(1) access by index but O(n) insertion. Linked lists have O(n) access but O(1) insertion at head."),
        ("What is a binary search tree?", "A tree where left child < parent < right child. Allows O(log n) search, insert, delete on average."),
    ]
    q, a = random.choice(qs)
    return {"q": q, "a": a, "topic": "Data Structures", "difficulty": d}

def _cs_complexity(d):
    import random
    qs = [
        ("Rank these: O(1), O(n log n), O(n^2), O(log n), O(n)", "O(1) < O(log n) < O(n) < O(n log n) < O(n^2)"),
        ("What is the time complexity of merge sort?", "O(n log n) in all cases (best, average, worst). Space: O(n)."),
    ]
    q, a = random.choice(qs)
    return {"q": q, "a": a, "topic": "Complexity Analysis", "difficulty": d}

def _general_q(subj, d):
    return {"q": f"Explain one key concept in {subj} that you find challenging.", "a": "This is an open-ended question. Write your understanding and compare with textbook definitions.", "topic": subj, "difficulty": d}


def get_references(subj):
    refs = {
        "Mathematics": [
            {"name": "Khan Academy Math", "url": "https://www.khanacademy.org/math", "type": "Course"},
            {"name": "MIT OCW Mathematics", "url": "https://ocw.mit.edu/courses/mathematics/", "type": "Lectures"},
            {"name": "Desmos Calculator", "url": "https://www.desmos.com/calculator", "type": "Tool"},
        ],
        "Physics": [
            {"name": "Khan Academy Physics", "url": "https://www.khanacademy.org/science/physics", "type": "Course"},
            {"name": "PhET Simulations", "url": "https://phet.colorado.edu/", "type": "Simulations"},
            {"name": "HyperPhysics", "url": "http://hyperphysics.phy-astr.gsu.edu/", "type": "Reference"},
        ],
        "Chemistry": [
            {"name": "Khan Academy Chemistry", "url": "https://www.khanacademy.org/science/chemistry", "type": "Course"},
            {"name": "Periodic Table", "url": "https://ptable.com/", "type": "Tool"},
        ],
        "Biology": [
            {"name": "Khan Academy Biology", "url": "https://www.khanacademy.org/science/biology", "type": "Course"},
        ],
        "Computer Science": [
            {"name": "CS50 (Harvard)", "url": "https://cs50.harvard.edu/", "type": "Course"},
            {"name": "LeetCode", "url": "https://leetcode.com/", "type": "Practice"},
            {"name": "Visualgo", "url": "https://visualgo.net/", "type": "Visualizations"},
        ],
    }
    return refs.get(subj, [])
