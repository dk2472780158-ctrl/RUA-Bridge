"""One RUA-Bridge GRPO visual localization probe. Runs on the project GPU via SSH."""
import io
import json
import sys
from pathlib import Path
import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration

BASE='Qwen/Qwen3-VL-2B-Instruct'
ADAPTER=Path('rua_train/vlm_grpo/outputs/lora_sft_grpo')


def load_infer():
    if not (ADAPTER/'adapter_model.safetensors').is_file():
        raise FileNotFoundError('Missing RUA-Bridge adapter')
    processor=AutoProcessor.from_pretrained(ADAPTER,local_files_only=True)
    base=Qwen3VLForConditionalGeneration.from_pretrained(BASE,torch_dtype=torch.bfloat16,device_map='auto',local_files_only=True)
    model=PeftModel.from_pretrained(base,ADAPTER).eval()
    def infer(msgs):
        with torch.inference_mode():
            inputs=processor.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt').to(model.device)
            tokens=model.generate(**inputs,max_new_tokens=96,do_sample=False)
            raw=processor.tokenizer.decode(tokens[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True).strip()
        return raw
    return infer


def main():
    infer=load_infer()
    image=Image.open(io.BytesIO(sys.stdin.buffer.read())).convert('RGB')
    boxes=json.loads(sys.argv[1])
    crops=[image.crop(box).resize((336,336)) for box in boxes]
    prompt=('Here are four numbered regions from a robot workspace. Task: put only the RED cube into the WHITE tray. '
            'Identify which region shows the red cube, and which region shows the white tray. '
            'Use integer region IDs 1 to 4. Output only JSON {"red":number,"tray":number}.')
    trials=[]
    for order in ([0,1,2,3],[3,2,1,0],[1,3,0,2],[2,0,3,1]):
        content=[]
        for i,index in enumerate(order,1):
            content.extend([dict(type='text',text=f'Region {i}:'),dict(type='image',image=crops[index])])
        content.append(dict(type='text',text=prompt))
        raw=infer([dict(role='user',content=content)])
        trials.append(dict(order=order,raw=raw))
    print(json.dumps(dict(model=BASE,adapter=str(ADAPTER),prompt=prompt,trials=trials)))


if __name__=='__main__' and len(sys.argv)==2:
    main()
