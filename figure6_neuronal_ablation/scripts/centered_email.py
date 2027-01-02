"""Run or join overnight monitoring and send one saved report per site/date."""
import argparse
import datetime as dt
from email.message import EmailMessage
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import centered_monitor as monitor


def send(site, recipient, report, stale):
    label = 'MIT' if site=='mit' else 'Northwestern Quest'
    subject = 'CEBRA morning report - '+label
    if stale:
        subject += ' (older snapshot)'
    agent = shutil.which('sendmail', path=os.environ.get('PATH','')+':/usr/sbin')
    if agent:
        msg = EmailMessage()
        msg['To'], msg['Subject'] = recipient, subject
        msg.set_content(report)
        cmd, body = [agent,'-i',recipient], msg.as_bytes()
    else:
        mail = shutil.which('mailx') or shutil.which('mail')
        if not mail:
            raise RuntimeError('No sendmail, mailx or mail available on this node')
        cmd, body = [mail,'-s',subject,recipient], report.encode()
    subprocess.run(cmd,input=body,check=True,timeout=60)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('site',choices=monitor.ARRAYS)
    parser.add_argument('--at',default='08:00')
    args=parser.parse_args()
    os.environ['TZ']='America/Chicago'
    time.tzset()
    now=dt.datetime.now()
    when=dt.datetime.combine(now.date(),dt.datetime.strptime(args.at,'%H:%M').time())
    if when<=now:
        when+=dt.timedelta(days=1)
    root=(Path.home()/'Programming' if args.site=='mit' else Path('/projects/p32072'))
    root=root/'data_eyeblink'/('centered_screen_250k_'+args.site)
    if not (root/'manifest_wide.json').is_file():
        parser.error('Missing grid at '+str(root))
    dest=root/'monitor'
    dest.mkdir(exist_ok=True)
    recipient='hsw@northwestern.edu'
    marker=dest/('mail-'+str(when.date())+'.sent')
    with (dest/'mail.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit('Morning mail already scheduled')
        if marker.exists():
            sys.exit('Already submitted for '+str(when.date()))
        agent = (shutil.which('sendmail', path=os.environ.get('PATH','')+':/usr/sbin')
                 or shutil.which('mailx') or shutil.which('mail'))
        print('Mail tool:',agent,flush=True)
        with (dest/'overnight.log').open('a') as log:
            subprocess.Popen([sys.executable,'-u',monitor.__file__,args.site,'--hours','12'],
                             stdout=log,stderr=subprocess.STDOUT)
        if agent is None:
            sys.exit('No local mail tool. Monitoring only, see morning.txt')
        print('Scheduled',args.site,when,'Central to',recipient,flush=True)
        time.sleep(max(0,when.timestamp()-time.time()))
        report=dest/'morning.txt'
        if not report.exists() or time.time()-report.stat().st_mtime>1200:
            subprocess.run([sys.executable,monitor.__file__,args.site,'--hours','0'])
        if not report.exists():
            sys.exit('No report available. Check overnight.log')
        send(args.site,recipient,report.read_text(),time.time()-report.stat().st_mtime>1200)
        marker.write_text(str(dt.datetime.now()))
        print('Submitted to local mail service',flush=True)


if __name__=='__main__':
    main()
