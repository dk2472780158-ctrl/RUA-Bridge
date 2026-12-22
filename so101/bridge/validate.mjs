import {readFileSync,readdirSync} from 'node:fs';
import {join} from 'node:path';
import assert from 'node:assert/strict';
import {observationFrameSchema,clientVersion} from 'hebbian-rua';
const field=join(import.meta.dirname,'..','field');
const sessions=join(field,'mac-sessions');
const {joints}=JSON.parse(readFileSync(join(field,'so101-calibration-v1.json')));
for (const s of readdirSync(sessions,{withFileTypes:true}).filter(x=>x.isDirectory())){
  const dir=join(sessions,s.name);
  const r=JSON.parse(readFileSync(join(dir,'observation.json')));
  assert.equal(r.model,777);
  assert.equal(r.raw_ticks.length,6);
  assert.equal(r.motion_command_sent,false);
  assert.ok(Math.abs(r.windows_ms.fixed-r.windows_ms.wrist)<=150);
  assert.ok(Math.abs(r.mac_arrival_ms.fixed-r.mac_arrival_ms.wrist)<=250);
  for (const role of ['fixed','wrist']){
    const jpg=readFileSync(join(dir,role+'.jpg'));
    const t=r.windows_ms[role]/1000;
    const packet=observationFrameSchema.parse({jpeg_base64:jpg.toString('base64'),retrieved_between_unix_seconds:[t,t]});
    assert.deepEqual(Buffer.from(packet.jpeg_base64,'base64'),jpg);
  }
  console.log(s.name,'Hebbian RUA',clientVersion,'2 image schemas OK; motion not authorized.');
  for (const j of joints) {
    const q=r.raw_ticks[j.id-1];
    if(q<j.soft_min || q>j.soft_max) console.warn('OUTSIDE SOFT RANGE',j.id,q,j.soft_min,j.soft_max);
  }
}
