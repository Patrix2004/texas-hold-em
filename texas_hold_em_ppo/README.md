# Texas Hold'em PPO

Uruchamiaj z katalogu NAD folderem `texas_hold_em_ppo` (np. PowerShell).

```powershell
python -m pip install -r texas_hold_em_ppo/requirements.txt
python -m unittest texas_hold_em_ppo.test_ppo -v
python -m texas_hold_em_ppo.training --smoke --out-dir runs/ppo_smoke
python -m texas_hold_em_ppo.training --episodes 1000000 --out-dir runs/ppo
python -m texas_hold_em_ppo.training --episodes 2000000 --out-dir runs/ppo --resume
python -m texas_hold_em_ppo.poker runs/ppo/best.pth --hands 200
```

Bez `--episodes` trening domyślnie obejmuje 10 mln rozdań. Parametry w config.py. Wznowienie wymaga zgodnej konfiguracji poza liczbą epizodów. Ctrl+C kończy pracę na granicy rozdania/aktualizacji; niekompletny rollout jest zachowany. Wczytuj resume.pth tylko z zaufanych źródeł. Checkpointy DQN są niezgodne.

PPO-Clip: wspólne warstwy 128-256-128, osobne głowice Actor i Critic, maskowana dystrybucja kategorialna, GAE, normalizacja advantage, 4 epoki aktualizacji na świeżym rolloucie (około 4096 decyzji). Gamma=1, ponieważ celem jest wynik całego rozdania. Self-play używa zamrożonych kopii polityki, które losują akcje. Ewaluacja również losuje z polityki; opcjonalnie `--deterministic` wybiera argmax. Zachowano boty i ich parametry z oryginału.

Wyniki: latest.pth, best.pth (najwyższa średnia nagroda po czterech baseline'ach), final.pth, resume.pth, history.json i wykresy. Jednostka rollout_steps to decyzje uczącego się agenta, a episodes to rozdania.

Testy jednostkowe PPO przeszły w środowisku tworzenia paczki. Test integracyjny z rzeczywistym PettingZoo/RLCard nie został wykonany (brak bibliotek i dostępu do instalacji); polecenie --smoke służy do jego wykonania lokalnie. Nie dołączono wytrenowanych wag.
