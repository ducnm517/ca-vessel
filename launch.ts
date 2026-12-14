import {spawn} from 'node:child_process';
import {fileURLToPath} from 'node:url';
const minutes=Number(process.env.MAX_MINUTES??120);if(!Number.isFinite(minutes)||minutes<=0||minutes>120)throw Error('MAX_MINUTES must be in (0,120]');
const child=spawn(process.execPath,['--experimental-strip-types',fileURLToPath(new URL('./run.ts',import.meta.url)),...process.argv.slice(2)],{stdio:'inherit',env:process.env});
const timer=setTimeout(()=>{console.log('Hard deadline reached; resume with RESUME=1.');child.kill('SIGKILL')},minutes*60000);child.on('exit',(code,signal)=>{clearTimeout(timer);process.exitCode=code??(signal?1:0)});process.on('SIGINT',()=>child.kill('SIGINT'));
