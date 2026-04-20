while true; do
[ -e stopme ] && break
uvicorn app:app --host 0.0.0.0 --port 8010 > unicorn.log
done