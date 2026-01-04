# Ensure dataset is present before importing/reading
from pathlib import Path
import importlib.util

ensure_script = Path(__file__).parent / "scripts" / "ensure_nsl_kdd.py"
if ensure_script.exists():
    spec = importlib.util.spec_from_file_location("ensure_nsl_kdd", str(ensure_script))
    ensure_mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(ensure_mod)  # type: ignore
        try:
            ensure_mod.ensure_dataset(Path("dataset") / "nsl_kdd.csv")
        except Exception as e:
            print(f"Warning: ensure_nsl_kdd failed: {e}")
    except Exception as e:
        print(f"Warning: failed to load ensure_nsl_kdd.py: {e}")
else:
    print("Warning: scripts/ensure_nsl_kdd.py not found; skipping dataset check.")


import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

# NSL-KDD files (KDDTrain+.txt / KDDTest+.txt) are raw CSVs without headers.
# They typically contain 41 feature columns + 'label' and optional 'difficulty' column.
FEATURE_NAMES = [
    'duration','protocol_type','service','flag','src_bytes','dst_bytes','land',
    'wrong_fragment','urgent','hot','num_failed_logins','logged_in','num_compromised',
    'root_shell','su_attempted','num_root','num_file_creations','num_shells',
    'num_access_files','num_outbound_cmds','is_host_login','is_guest_login','count',
    'srv_count','serror_rate','srv_serror_rate','rerror_rate','srv_rerror_rate',
    'same_srv_rate','diff_srv_rate','srv_diff_host_rate','dst_host_count',
    'dst_host_srv_count','dst_host_same_srv_rate','dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate','dst_host_srv_diff_host_rate','dst_host_serror_rate',
    'dst_host_srv_serror_rate','dst_host_rerror_rate','dst_host_srv_rerror_rate'
]

data_path = Path("dataset") / "nsl_kdd.csv"
# Peek at first line to determine column count
with data_path.open("r", encoding="utf-8", errors="replace") as f:
    first_line = f.readline()

if not first_line:
    raise RuntimeError(f"Dataset {data_path} is empty")

sample_cols = len(first_line.strip().split(','))
if sample_cols == len(FEATURE_NAMES) + 2:
    # features + label + difficulty
    col_names = FEATURE_NAMES + ['label', 'difficulty']
    data = pd.read_csv(data_path, names=col_names, header=None)
elif sample_cols == len(FEATURE_NAMES) + 1:
    # features + label
    col_names = FEATURE_NAMES + ['label']
    data = pd.read_csv(data_path, names=col_names, header=None)
else:
    # fallback: try to read with header inferred
    data = pd.read_csv(data_path)

# Verify required columns present
required_cols = {'protocol_type', 'service', 'flag', 'label'}
if not required_cols.issubset(set(data.columns)):
    raise RuntimeError(f"Dataset missing required columns: {required_cols - set(data.columns)}")

# Encode categorical columns
encoder = LabelEncoder()
for col in ['protocol_type', 'service', 'flag']:
    data[col] = encoder.fit_transform(data[col])

# Encode labels
data['label'] = encoder.fit_transform(data['label'])

X = data.drop('label', axis=1)
y = data['label']

scaler = StandardScaler()
X = scaler.fit_transform(X)

print("Data Preprocessing Completed")
