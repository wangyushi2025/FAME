"""Small, download-free tests of native model/processor serialization."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer, models
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoProcessor, Qwen2TokenizerFast, Wav2Vec2FeatureExtractor

from target_speaker_asr.configuration_fame import FameConfig
from target_speaker_asr.modeling_fame import FameForConditionalGeneration
from target_speaker_asr.processing_fame import FameProcessor


def tiny_config():
    return FameConfig(
        encoder_config={'hidden_size':8,'num_hidden_layers':1,'num_attention_heads':2,
                        'intermediate_size':16,'conv_dim':[4],'conv_kernel':[3],'conv_stride':[320],
                        'num_conv_pos_embeddings':8,'num_conv_pos_embedding_groups':2,
                        'do_stable_layer_norm':True},
        decoder_config={'audio_token_id':2,'text_config':{'vocab_size':32,'hidden_size':16,
                        'intermediate_size':32,'num_hidden_layers':1,'num_attention_heads':2,
                        'num_key_value_heads':1,'head_dim':8,
                        'rope_scaling':{'rope_type':'default','mrope_section':[1,1,2]}}},
        projector_config={'wavlm_dim':8,'projector_dim':8,'llm_dim':16,'stack_factor':4},
        eos_token_id=[1],pad_token_id=0,
        auto_map={'AutoConfig':'configuration_fame.FameConfig',
                  'AutoModel':'modeling_fame.FameForConditionalGeneration',
                  'AutoModelForCausalLM':'modeling_fame.FameForConditionalGeneration'})


def tiny_processor():
    names=['<|endoftext|>','<|im_end|>','<|audio_pad|>','<|audio_start|>','<|audio_end|>','<|unk|>','a']
    tokenizer=Qwen2TokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(
        {name:i for i,name in enumerate(names)},unk_token='<|unk|>')),
        pad_token=names[0],eos_token=names[1],unk_token='<|unk|>',
        extra_special_tokens={'audio_token':names[2],'audio_bos_token':names[3],'audio_eos_token':names[4]})
    template="{% for m in messages %}{% if m['role']=='user' %}<|audio_start|><|audio_pad|><|audio_end|>{% endif %}{% endfor %}"
    return FameProcessor(Wav2Vec2FeatureExtractor(return_attention_mask=True), tokenizer,
                         encoder_config={'conv_dim':[4],'conv_kernel':[3],'conv_stride':[320],'add_adapter':False},
                         chat_template=template)


class NativeFormatTests(unittest.TestCase):
    def test_deepspeed_is_not_a_required_custom_code_dependency(self):
        from transformers.dynamic_module_utils import get_imports
        import target_speaker_asr.modeling_fame as implementation
        self.assertNotIn('deepspeed',get_imports(implementation.__file__))

    def test_auto_classes_and_lossless_mixed_precision_round_trip(self):
        torch.manual_seed(17)
        model=FameForConditionalGeneration(tiny_config()).eval()
        processor=tiny_processor()
        inputs=processor(audio=np.arange(4000,dtype=np.float32)/4000,
                         enrollment=np.ones(16000,dtype=np.float32),return_tensors='pt')
        with torch.inference_mode():
            expected=model.generate(**inputs,max_new_tokens=2,do_sample=False)
        self.assertEqual(model.language_model.dtype,torch.bfloat16)
        before={key:value.clone() for key,value in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory,max_shard_size='10KB')
            processor.save_pretrained(directory)
            self.assertEqual({p.name for p in Path(directory).glob('*.py')},
                             {'configuration_fame.py','modeling_fame.py','processing_fame.py'})
            loaded_config=AutoConfig.from_pretrained(directory,trust_remote_code=True,local_files_only=True)
            self.assertEqual(loaded_config.model_type,'fame')
            loaded,info=AutoModel.from_pretrained(directory,trust_remote_code=True,local_files_only=True,
                                                  dtype='auto',output_loading_info=True)
            self.assertEqual(info['missing_keys'],[])
            self.assertEqual(info['unexpected_keys'],[])
            self.assertEqual(loaded.audio_encoder.dtype,torch.float32)
            self.assertEqual(loaded.projector.proj1.weight.dtype,torch.float32)
            self.assertEqual(loaded.language_model.dtype,torch.bfloat16)
            for key,value in loaded.state_dict().items():
                self.assertEqual(value.dtype,before[key].dtype,key)
                self.assertTrue(torch.equal(value,before[key]),key)
            restored=AutoProcessor.from_pretrained(directory,trust_remote_code=True,local_files_only=True)
            actual_inputs=restored(audio=np.arange(4000,dtype=np.float32)/4000,
                                   enrollment=np.ones(16000,dtype=np.float32),return_tensors='pt')
            for key,value in inputs.items():
                self.assertTrue(torch.equal(value,actual_inputs[key]),key)
            with torch.inference_mode():
                actual=loaded.generate(**actual_inputs,max_new_tokens=2,do_sample=False)
                output=loaded(**actual_inputs,return_dict=True)
            self.assertTrue(torch.equal(expected,actual))
            self.assertEqual(output.logits.shape[:2],actual_inputs['input_ids'].shape)
            causal=AutoModelForCausalLM.from_pretrained(directory,trust_remote_code=True,local_files_only=True)
            self.assertEqual(causal.config.model_type,'fame')
            second=Path(directory)/'round-trip'
            loaded.save_pretrained(second,max_shard_size='10KB')
            restored.save_pretrained(second)
            again=AutoModel.from_pretrained(second,trust_remote_code=True,local_files_only=True)
            for key,value in again.state_dict().items():
                self.assertEqual(value.dtype,before[key].dtype,key)
                self.assertTrue(torch.equal(value,before[key]),key)

    def test_processor_batching_and_input_validation(self):
        processor=tiny_processor()
        wave=np.ones(4000,dtype=np.float32)
        batch=processor(audio=[wave,wave[:2000]],enrollment=wave)
        self.assertEqual(batch['input_values'].shape,(2,4000))
        self.assertEqual(batch['enroll_values'].shape,(2,64000))
        for kwargs in [dict(audio=wave,enrollment=[]),dict(audio=wave,enrollment=wave,return_tensors='np'),
                       dict(audio=wave,enrollment=wave,sampling_rate=0),
                       dict(audio=[wave,wave],enrollment=[wave,wave,wave])]:
            with self.assertRaises(ValueError):processor(**kwargs)

    def test_processor_loads_without_model_or_preexisting_custom_code_cache(self):
        processor=tiny_processor()
        wave=np.arange(4000,dtype=np.float32)/4000
        expected=processor(audio=wave,enrollment=wave)
        with tempfile.TemporaryDirectory() as directory:
            processor.save_pretrained(directory)
            restored=AutoProcessor.from_pretrained(directory,trust_remote_code=True,local_files_only=True)
            actual=restored(audio=wave,enrollment=wave)
            for key,value in expected.items():
                self.assertTrue(torch.equal(value,actual[key]),key)


if __name__=='__main__':
    unittest.main()
