# CA
Node 22.16+

Demo : <https://ducnm517.github.io/ca-vessel/>



PowerShell:
```
node --experimental-strip-types launch.ts smoke all results/smoke
node --experimental-strip-types launch.ts full all results/full
python analyze.py results/full
```


To run demo (localhost port 8000):
```
python -m http.server 8000
```
