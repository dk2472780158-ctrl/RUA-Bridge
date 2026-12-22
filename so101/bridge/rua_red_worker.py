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


def main():
    image=Image.open(io.BytesIO(sys.stdin.buffer.read())).convert('RGB')
    if not (ADAPTER/'adapter_model.safetensors').is_file():
        raise FileNotFoundError('Missing RUA-Bridge adapter')
    processor=AutoProcessor.from_pretrained(ADAPTER,local_files_only=True)
    base=Qwen3VLForConditionalGeneration.from_pretrained(BASE,torch_dtype=torch.bfloat16,device_map='auto',local_files_only=True)
    model=PeftModel.from_pretrained(base,ADAPTER).eval()
    prompt=('RUA-Bridge single pick-and-place visual grounding. Only the RED cube should go into the empty WHITE tray. '
            'Do not move the other cubes. Locate the center of the visible red cube and center of the interior of the white tray. '
            'Use integer x,y normalized to 0..1000, origin upper left. Return only JSON of the form '
            '{"red":[x,y],"tray":[x,y]}. Use null for a missing point.')
    msgs=[dict(role='user',content=[dict(type='image',image=image),dict(type='text',text=prompt)])]
    with torch.inference_mode():
        inputs=processor.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt').to(model.device)
        tokens=model.generate(**inputs,max_new_tokens=96,do_sample=False)
        raw=processor.tokenizer.decode(tokens[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True).strip()
    print(json.dumps(dict(model=BASE,adapter=str(ADAPTER),prompt=prompt,raw=raw)))


if __name__=='__main__':
    main()
