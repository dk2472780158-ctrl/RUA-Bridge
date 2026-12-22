import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {observationFrameSchema,clientVersion} from 'hebbian-rua';
const read = file=>readFileSync(new URL('../field/'+file,import.meta.url));
const times=JSON.parse(read('transfer.json'));
for (const role of ['fixed','wrist']){
  const t=times[role].at(-1)[0]/1000;
  const jpg=read(role+'.jpg');
  assert.equal(jpg.readUInt16BE(0),0xffd8);
  assert.equal(jpg.readUInt16BE(jpg.length-2),0xffd9);
  const packet=observationFrameSchema.parse({jpeg_base64:jpg.toString('base64'),retrieved_between_unix_seconds:[t,t]});
  assert.deepEqual(Buffer.from(packet.jpeg_base64,'base64'),jpg);
  console.log(clientVersion,role,jpg.length,'bytes; software sample timestamp',t);
}
