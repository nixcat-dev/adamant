"""Chat templates: the generation block, and Qwen4's unset effort."""
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.models.qwen4exp import Qwen4Exp
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "models" / "Qwen4-35B-A3B-UD-Q8_K_XL.basalt"

# The pack's own fallback is high. The server states xhigh when the request sets none.
QWEN4 = """
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- if enable_thinking is none -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- elif enable_thinking -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
    {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}
        {{- raise_exception('conflicting thinking settings') -}}
    {%- endif -%}
    {%- set effort = 'off' -%}
{%- endif -%}
{{- 'Reasoning effort is set to ' + effort + '.' -}}
{%- for message in messages -%}
    {%- if message.get('role') == 'assistant' -%}
        {%- generation -%}{{- message.get('content') -}}{%- endgeneration -%}
    {%- else -%}
        {{- message.get('content') -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {%- generation -%}{{- '<think>' -}}
    {%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}
    {%- endgeneration -%}
{%- endif -%}
"""


class GenerationBlock(unittest.TestCase):
    def test_the_body_is_kept(self):
        tpl = ChatTemplate("{% if true %}{% generation %}kept{% endgeneration %}{% endif %}")
        self.assertEqual(tpl.render([]), "kept")

    def test_trimmed_tags_do_not_add_space(self):
        tpl = ChatTemplate("{%- generation -%}A{%- endgeneration -%}")
        self.assertEqual(tpl.render([]), "A")


class Qwen4DefaultEffort(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(QWEN4), dialect=Qwen4Exp())

    def test_an_unset_effort_is_xhigh(self):
        text = self.svc.render_prompt([{"role": "user", "content": "Hi"}], None, {})
        self.assertIn("Reasoning effort is set to xhigh.", text)
        self.assertNotIn("set to high.", text)
        self.assertTrue(text.endswith("<think>"), text)

    def test_thinking_off_stays_off(self):
        text = self.svc.render_prompt([{"role": "user", "content": "Hi"}], None, {"enable_thinking": False})
        self.assertIn("Reasoning effort is set to off.", text)
        self.assertTrue(text.endswith("<think></think>"), text)

    def test_an_assistant_span_is_rendered(self):
        text = self.svc.render_prompt(
            [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "There"}], None, {})
        self.assertIn("There", text)


class PackTemplate(unittest.TestCase):
    def test_the_pack_template_compiles_and_defaults_to_xhigh(self):
        if not PACK.is_file():
            self.skipTest("Qwen4 pack is not on disk")
        import sys
        sys.path.insert(0, str(ROOT))
        from tools.model_file import ModelFile
        source = ModelFile(PACK).read("tokenizer/chat_template.jinja").decode("utf-8")
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(source), dialect=Qwen4Exp())
        text = svc.render_prompt([{"role": "user", "content": "Hello"}], None, {})
        self.assertTrue(text.startswith("<|im_start|>system\nReasoning effort is set to xhigh."), text[:120])
        self.assertIn("<|im_start|>user\nHello<|im_end|>\n", text)
        self.assertTrue(text.endswith("<|im_start|>assistant\n<think>"), text[-40:])
        calls = [{"function": {"name": "read", "arguments": {"path": "a.txt"}}}]
        with_call = svc.render_prompt(
            [{"role": "assistant", "content": "ok", "tool_calls": calls}], None, {"reasoning_effort": "low"})
        self.assertIn("<function=read>", with_call)
        self.assertIn("<parameter=path>\na.txt\n</parameter>", with_call)
