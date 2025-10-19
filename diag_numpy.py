import sys, os, traceback
print('exe:', sys.executable)
print('cwd:', os.getcwd())
print('\n--- sys.path ---')
for p in sys.path:
    print(p)
print('\n--- cwd listing ---')
for name in sorted(os.listdir('.')):
    print(name)
print('\n--- try import numpy ---')
try:
    import numpy as np
    print('numpy OK', getattr(np, '__file__', None), getattr(np, '__version__', None))
    try:
        import numpy.__config__ as cfg
        print('numpy.__config__ OK, module file:', getattr(cfg, '__file__', None))
    except Exception:
        print('numpy.__config__ import failed:')
        traceback.print_exc()
except Exception:
    print('import numpy failed:')
    traceback.print_exc()
