from pathlib import Path
import sys

# Ensure project root is on sys.path so sibling modules (like preprocessing) can be imported
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

try:
    import preprocessing as p
except Exception as e:
    print(f"Failed to import preprocessing: {e}")
    raise

X = getattr(p, 'X', None)
y = getattr(p, 'y', None)
print('X type:', type(X))
print('y type:', type(y))
try:
    print('X shape:', X.shape)
    print('y shape:', y.shape)
except Exception as e:
    print('Could not get shapes:', e)
