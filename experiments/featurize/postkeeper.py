"""Launch the existing downstream pipeline once all 408 frozen results are committed."""
from pathlib import Path
from common import BASE,append,atomic,digest,now,read,require,stamp
from frun import SCR,R,STOP,lease
import fcntl,sys,time,subprocess,os,traceback
def main():
    fd=(SCR/'continuation.lock').open('a')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while subprocess.run(['tmux','has-session','-t','=mm26confirm'],capture_output=True).returncode==0:
        time.sleep(5)
    if STOP.exists() or lease()<=300:return
    if not (R/'confirm.done').exists():
        print(now(),'no confirmation commit; waiting for review',flush=True)
        return
    require(read(R/'confirm.done')['count']==408 and read(R/'confirm.done')['source']==digest(R/'confirm_jobs.json'),'wrong confirmation queue')
    if not (R/'post.done').exists():
        print(now(),'confirmation committed; continuing with the original sequential stages',flush=True)
        proc=subprocess.Popen([sys.executable,'-u','-B',str(BASE/'fpost.py')],cwd=BASE,pass_fds=(fd.fileno(),))
        while proc.poll() is None:
            try:proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    row=Path('/proc/stat').read_text().splitlines()[0].split()[1:9]
                    mem=next(s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')).split()[1]
                    child=Path('/proc',str(proc.pid),'task',str(proc.pid),'children').read_text().strip().split()
                    rss=cpu=None
                    if len(child)==1:
                        v=Path('/proc',child[0],'stat').read_text().split()
                        rss=int(v[23])*os.sysconf('SC_PAGE_SIZE');cpu=(int(v[13])+int(v[14]))/os.sysconf('SC_CLK_TCK')
                    append(R/'post_usage.jsonl',dict(utc=now(),system_jiffies=list(map(int,row)),available_kib=int(mem),rss=rss,worker_cpu_seconds=cpu))
                except (FileNotFoundError,ProcessLookupError):pass
        print(now(),'post exit',proc.returncode,flush=True)
        if proc.returncode or not (R/'post.done').exists():return
    print(now(),'all post stages returned; ready for final seal',flush=True)
if __name__=='__main__':main()
