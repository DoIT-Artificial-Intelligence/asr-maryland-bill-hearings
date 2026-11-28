export PATH=$HOME/.local/bin:$PATH
until [ -f ~/done.flag ]; do sleep 20; done
uv run ~/run_parakeet_pinned.py ~/data/1h ~/hyp nvidia/parakeet-tdt-0.6b-v3 > ~/parakeet_v3.log 2>&1
echo V3_EXIT=$? >> ~/parakeet_v3.log
