"""External test of port recognition on real open SRAM macros (IHP SG13G2, ORFS platform files).
(1) Port roles read from the Liberty view: address = pins named by `address :`, data-in = bus with memory_write(),
    data-out = bus with memory_read(), clock = related_pin of rising-edge setup/hold checks; everything else = other.
(2) The character n-gram classifier of Section 4.6, trained on all 45 labelled names of the commercial flow,
    applied to the macro pin names it has never seen. Ground truth: the Liberty roles. Power pins (pg_pin) are excluded."""
import re, os, json, glob, sys
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
def liberty_roles(path):
    t = open(path).read(); roles = {}
    names = set(re.findall(r'(?<!pg_)(?:pin|bus)\s*\(\s*([A-Za-z_]\w*)\s*[\)\[]', t))
    addr = set(re.findall(r'address\s*:\s*"?([A-Za-z_]\w*)', t))
    for m in re.finditer(r'bus\s*\(\s*(\w+)\s*\)\s*\{', t):
        body = t[m.end():m.end() + 3000].split('bus(')[0]
        if 'memory_write' in body: roles[m.group(1)] = 'data_in'
        if 'memory_read' in body: roles[m.group(1)] = 'data_out'
    clk = set(re.findall(r'clocked_on\s*:\s*"?(\w+)', t)) | set(re.findall(r'timing_type\s*:\s*(?:setup|hold)_rising\s*;\s*related_pin\s*:\s*"(\w+)"', t))
    for m in re.finditer(r'pin\s*\(\s*(\w+)\s*\)\s*\{([^{}]*)', t):
        if re.search(r'clock\s*:\s*"?true', m.group(2)): clk.add(m.group(1))
    for n in names:
        roles.setdefault(n, 'address' if n in addr else 'clock' if n in clk else 'other')
    return roles
if __name__ == "__main__":
    libs = sorted(glob.glob('lib/RM_IHPSG13_1P_*.lib')); R = {}
    for f in libs:
        r = liberty_roles(f)
        for k, v in r.items(): R.setdefault(k, set()).add(v)
    assert all(len(v) == 1 for v in R.values()), R
    truth = {k: v.pop() for k, v in R.items()}
    src = os.path.join(os.environ.get("MBIST_DATA_DIR", "commercial_data"), "verilog_signals.json")
    d = json.load(open(src)); X = [x["code"].lower() for x in d]; y = [x["label"] for x in d]
    v = CountVectorizer(analyzer="char", ngram_range=(1, 3)).fit(X)
    m = LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000).fit(v.transform(X), y)
    names = sorted(truth); pred = m.predict(v.transform([n.lower() for n in names]))
    rows = [dict(pin=n, liberty=truth[n], classifier=p) for n, p in zip(names, pred)]
    out = dict(macros=[os.path.basename(f) for f in libs], n_pins=len(names), liberty_roles=truth,
               classifier_accuracy=sum(r['liberty'] == r['classifier'] for r in rows) / len(rows), rows=rows)
    json.dump(out, open('port_liberty.json', 'w'), indent=1)
    for r in rows: print(f"{r['pin']:14s} liberty={r['liberty']:9s} classifier={r['classifier']}")
    print('classifier accuracy on unseen real macro pins: %.1f%% (%d pins, %d macros)' % (100 * out['classifier_accuracy'], len(rows), len(libs)))
