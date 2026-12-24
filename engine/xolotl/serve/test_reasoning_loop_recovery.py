"""CPU-only regression for opt-in reasoning recovery: python -m unittest serve.test_reasoning_loop_recovery."""
import threading
import unittest
from serve.server import (Service, ByteTokenizer, MockEngine, HIGH_EFFORT,
                          reasoning_repeat_coverage, repeated_passage_tail, focused_recovery_prompt)


class Tokenizer(ByteTokenizer):
    def token_bytes(self, token):
        return self.SPECIALS[token - 256].encode() if token >= 256 else bytes([token])


class InklingTokenizer(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + [
        '<|message_model|>',
        '<|content_thinking|>',
        '<|content_text|>',
        '<|content_invoke_tool_json|>',
        '<|end_message|>',
        '<|content_model_end_sampling|>',
    ]

    def token_bytes(self, token):
        return self.SPECIALS[token - 256].encode() if token >= 256 else bytes([token])


class RecordingEngine(MockEngine):
    def __init__(self, tokenizer, scripts):
        super().__init__(tokenizer, scripts, max_context=100000)
        self.calls = []
        self.sampling_calls = []
        self.sampling_objects = []

    def generate(self, ids, max_new, sampling, cancel, **kwargs):
        self.calls.append((list(ids), max_new))
        self.sampling_calls.append(dict(sampling or {}))
        self.sampling_objects.append(sampling)
        yield from super().generate(ids, max_new, sampling, cancel, **kwargs)


class ReasoningLoopRecovery(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer()
        self.ids = self.tok.encode('<|im_start|>system\n' + HIGH_EFFORT +
            '<|im_end|>\n<|im_start|>user\nSolve this unchanged task<|im_end|>\n'
            '<|im_start|>assistant\n<think>\n', parse_special=True)
        self.loop = 'Need maybe Agent support agent seven b. ' * 700

    def test_repetition_and_novel_work(self):
        self.assertEqual(reasoning_repeat_coverage(' '.join(str(i) for i in range(4000))), 0)
        self.assertGreater(reasoning_repeat_coverage(self.loop), .9)

    def test_short_alternating_passages_before_coverage_window(self):
        a = 'The extension writes the envelope before opening the app. The callback then reads the shared inbox. '
        b = 'But the foreground callback could arrive first. Check the timestamps before assuming the order. '
        loop = (a + b) * 3 + 'The extension writes'
        self.assertTrue(repeated_passage_tail(loop))
        self.assertEqual(reasoning_repeat_coverage(loop), 0)
        self.assertFalse(repeated_passage_tail((a + b) * 2 + 'Then the test recorded the actual order.'))
        self.assertFalse(repeated_passage_tail(' '.join(str(i) for i in range(3000))))

    def test_inkling_stops_short_loop_even_after_wrap(self):
        passage = ('The first callback reads the shared inbox while the extension writes the envelope. '
                   'Check which callback actually ran first instead of guessing the event order. ')
        engine = RecordingEngine(self.tok, [passage * 50, passage * 50])
        service = Service(engine, self.tok, None)
        service.family = 'inkling2'  # byte-token mock uses the ordinary <think> markers
        service.reasoning_loop_recovery = 'wrap'
        service.answer_room = False
        events = list(service.run(self.ids, True, [], 12000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 2)
        done = events[-1][1]
        self.assertEqual(done['reasoning_recoveries'], 1)
        self.assertEqual(done['finish'], 'length')
        self.assertLess(done['completion_tokens'], 2000)

    def test_real_inkling_parser_catches_answer_loop_after_forced_wrap(self):
        """Regression: InklingOutputParser.clean is False inside an open <|content_text|> block."""
        tok = InklingTokenizer()
        ids = tok.encode('<|message_user|><|content_text|>Fix share inbox<|end_message|>', parse_special=True)
        passage = ('The first callback reads the shared inbox while the extension writes the envelope. '
                   'Check which callback actually ran first instead of guessing the event order. ')
        engine = RecordingEngine(tok, [
            '<|message_model|><|content_thinking|>' + passage * 50,
            '<|message_model|><|content_text|>' + passage * 50,
        ])
        service = Service(engine, tok, None)
        service.set_family('inkling2')
        service.reasoning_loop_recovery = 'wrap'
        service.answer_room = False
        events = list(service.run(ids, True, [], 16384, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 2)
        done = events[-1][1]
        self.assertEqual(done['reasoning_recoveries'], 1)
        self.assertEqual(done['finish'], 'length')
        self.assertLess(done['completion_tokens'], 2500)

    def test_real_inkling_parser_catches_long_answer_loop_without_forced_wrap(self):
        """Natural thinking end followed by a 330+ word cycle with an interleaved digression still stops early."""
        tok = InklingTokenizer()
        ids = tok.encode('<|message_user|><|content_text|>Fix share inbox<|end_message|>', parse_special=True)
        long_cycle = (
            'Actually let me think about this differently. The user said we did not go through the URL path. '
            'This is a statement rather than a new request, and the user wants the app to open and send without '
            'manual intervention. The extension writes to a unique pasteboard per transfer, and the app tries to '
            'read it, but the app does not know the UUID because onOpenURL is never called when the app is '
            'already running in the background. So the app reads the fixed inbox as a fallback, which stays empty. '
            'Wait let me check the code again: the extension writes to the unique pasteboard and passes the UUID '
            'in the URL, yet the app never receives the URL, so ShareTextInbox.take() returns empty every time. '
            'How can the app find the unique pasteboard without receiving the URL from the share extension? '
        )
        digression = (
            'I have thought about this long enough; time to give my answer. '
            'Let me stop and try a different angle on the pasteboard fallback behavior. '
        )
        answer = (long_cycle * 2 + digression + long_cycle * 6)
        engine = RecordingEngine(tok, [
            '<|message_model|><|content_thinking|>Brief check of the flow.<|end_message|>'
            '<|message_model|><|content_text|>' + answer + '<|end_message|><|content_model_end_sampling|>',
        ])
        service = Service(engine, tok, None)
        service.set_family('inkling2')
        service.reasoning_loop_recovery = 'wrap'
        service.answer_room = False
        events = list(service.run(ids, True, [], 16384, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 1)
        done = events[-1][1]
        self.assertEqual(done['finish'], 'length')
        self.assertLess(done['completion_tokens'], 6000)

    def test_real_inkling_parser_keeps_short_table_rows_and_tool_calls(self):
        """Short repeated rows without a forced wrap and valid JSON tool calls must not be aborted."""
        tok = InklingTokenizer()
        ids = tok.encode('<|message_user|><|content_text|>Show summary<|end_message|>', parse_special=True)
        # 3 short identical boilerplate rows (< 64 words each, total < 800 words) plus intro > 512 bytes so the check runs
        intro = ' '.join(f'entry_{i}' for i in range(80)) + '\n'
        short_row = '| col_a | col_b | col_c | status ok | value 123 | note same | extra ok |\n'
        tool_call = '<|message_model|>read<|content_invoke_tool_json|>{"name":"read","args":{"path":"a.swift"}}<|end_message|>'
        engine = RecordingEngine(tok, [
            '<|message_model|><|content_thinking|>Ready.<|end_message|>'
            '<|message_model|><|content_text|>' + intro + short_row * 3 + '<|end_message|>'
            + tool_call + '<|content_model_end_sampling|>',
        ])
        service = Service(engine, tok, None)
        service.set_family('inkling2')
        service.stop_ids.update(tok.encode('<|content_model_end_sampling|>', parse_special=True))
        service.reasoning_loop_recovery = 'wrap'
        service.answer_room = False
        events = list(service.run(ids, True, [], 16384, {}, threading.Event()))
        done = events[-1][1]
        self.assertEqual(done['finish'], 'stop')
        calls = [e for kind, e in events if kind == 'event' and e.kind == 'tool_call']
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].call.name, 'read')

    def test_real_inkling_parser_does_not_abort_valid_structured_json_blocks(self):
        """Regression: repeated JSON schema keys across OCR blocks must not trip the prose answer loop guard."""
        import json
        tok = InklingTokenizer()
        ids = tok.encode('<|message_user|><|content_text|>Extract OCR plan<|end_message|>', parse_special=True)
        blocks = [
            {
                'id': f'b{i}',
                'kind': 'text',
                'action': 'keep',
                'bbox': [50, 40 * i, 900, 40 * i + 30],
                'text': f'Document line number {i}: application data {100000 + i * 17}',
                'rows': [],
                'reason': f'Visible field {i} on the form.',
                'related_to': [],
            }
            for i in range(1, 21)
        ]
        plan = json.dumps({
            'schema_version': 2,
            'title': 'Refund application',
            'warnings': ['Handwriting partially faint.'],
            'groups': [],
            'blocks': blocks,
        }, ensure_ascii=False, separators=(',', ':'))
        # Verify the prose n-gram metric WOULD have false-positived without the structured_answer guard.
        self.assertGreaterEqual(reasoning_repeat_coverage(plan, min_words=800), 0.5)
        engine = RecordingEngine(tok, [
            '<|message_model|><|content_text|>' + plan + '<|end_message|><|content_model_end_sampling|>',
        ])
        service = Service(engine, tok, None)
        service.set_family('inkling2')
        service.stop_ids.update(tok.encode('<|content_model_end_sampling|>', parse_special=True))
        service.reasoning_loop_recovery = 'wrap'
        service.answer_room = False
        sampling = {'response_format': {'type': 'json_schema', 'json_schema': {'name': 'kb_capture_plan'}}}
        events = list(service.run(ids, False, [], 16384, sampling, threading.Event()))
        done = events[-1][1]
        self.assertEqual(done['finish'], 'stop')
        content = ''.join(e.text or '' for kind, e in events if kind == 'event' and e.kind == 'content')
        self.assertEqual(json.loads(content)['blocks'][-1]['id'], 'b20')

    def test_real_inkling_parser_still_stops_actually_looping_structured_json(self):
        """An identical JSON block repeated verbatim 3+ times still triggers repeated_passage_tail."""
        tok = InklingTokenizer()
        ids = tok.encode('<|message_user|><|content_text|>Extract OCR plan<|end_message|>', parse_special=True)
        stuck_block = (
            '{"id":"b13","kind":"text","action":"keep","bbox":[58,410,455,430],'
            '"text":"Beneficiary bank: Example Bank, IBAN XX00 0000 0000 0000 0000 0000 0000, ID 0000000000",'
            '"rows":[],"reason":"Repeated bank details block from the scanned refund form.","related_to":[]},'
        )
        engine = RecordingEngine(tok, [
            '<|message_model|><|content_text|>{"schema_version":2,"blocks":[' + stuck_block * 20,
        ])
        service = Service(engine, tok, None)
        service.set_family('inkling2')
        service.stop_ids.update(tok.encode('<|content_model_end_sampling|>', parse_special=True))
        service.reasoning_loop_recovery = 'wrap'
        service.answer_room = False
        sampling = {'response_format': {'type': 'json_schema', 'json_schema': {'name': 'kb_capture_plan'}}}
        events = list(service.run(ids, False, [], 16384, sampling, threading.Event()))
        done = events[-1][1]
        self.assertEqual(done['finish'], 'length')
        self.assertLess(done['completion_tokens'], 4000)

    def test_a_loop_written_as_one_long_word(self):
        """#1753: a 24k-digit string cycling an 11-digit pattern is one word to the split and never one token twice."""
        self.assertEqual(reasoning_repeat_coverage('Counting the digits of 9^104. ' + '58747693387' * 3000), 1)
        counted = 'Digits: ' + ''.join(str(i) for i in range(1000))     # 2,893 chars that never repeat
        self.assertEqual(reasoning_repeat_coverage(counted), 0)
        self.assertEqual(reasoning_repeat_coverage('58747693387' * 100), 0)   # a tail too short to judge

    def test_user_instruction_is_never_rewritten(self):
        ids = self.tok.encode('<|im_start|>user\n' + HIGH_EFFORT, parse_special=True)
        self.assertIsNone(focused_recovery_prompt(self.tok, ids, []))

    def test_preserves_task_and_exact_generated_tokens(self):
        generated = self.tok.encode('中文 partially checked code', parse_special=False)
        prompt = focused_recovery_prompt(self.tok, self.ids, generated)
        self.assertEqual(prompt[-len(generated):], generated)
        self.assertIn('Solve this unchanged task', self.tok.decode(prompt))
        self.assertNotIn('</think>', self.tok.decode(prompt))

    def run_case(self, enabled):
        engine = RecordingEngine(self.tok, [self.loop,
            'I have verified the solution.\n</think>\nComplete solution.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = enabled
        events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        return engine, events

    def test_old_explicit_sampler_recovers_without_mutating_request(self):
        engine = RecordingEngine(self.tok, [self.loop,
            'Verified.\n</think>\nComplete solution.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        request = {'temperature': .2, 'presence_penalty': 0, 'top_p': .95, 'top_k': 64, 'seed': 2}
        list(service.run(self.ids, True, [], 40000, request, threading.Event()))
        self.assertEqual(engine.sampling_calls[0], request)
        self.assertEqual(engine.sampling_calls[1]['temperature'], 1.0)
        self.assertEqual(engine.sampling_calls[1]['presence_penalty'], 1.5)
        self.assertEqual(engine.sampling_calls[1]['top_k'], 64)      # a client's top_k and top_p are never touched
        self.assertEqual(engine.sampling_calls[1]['top_p'], .95)
        self.assertEqual(engine.sampling_calls[1]['seed'], request['seed'])
        self.assertEqual(request['temperature'], .2)
        self.assertEqual(request['presence_penalty'], 0)

    def test_frozen_cohort_sampler_is_unchanged_during_recovery(self):
        engine = RecordingEngine(self.tok, [self.loop, 'Done.\n</think>\nComplete solution.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        sampler = {'temperature': 1.0, 'top_p': .95, 'top_k': 20, 'presence_penalty': 1.5, 'seed': 2}
        list(service.run(self.ids, True, [], 40000, sampler, threading.Event()))
        self.assertEqual(len(engine.sampling_objects), 2)
        self.assertIs(engine.sampling_objects[0], engine.sampling_objects[1])
        self.assertIs(engine.sampling_objects[1], sampler)

    def test_a_lower_top_p_and_top_k_are_never_raised_or_lowered(self):
        engine = RecordingEngine(self.tok, [self.loop, 'Verified.\n</think>\nComplete solution.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = "recover"
        list(service.run(self.ids, True, [], 40000, {'temperature': 0, 'top_p': .5, 'top_k': 5}, threading.Event()))
        self.assertEqual((engine.sampling_calls[1]['top_p'], engine.sampling_calls[1]['top_k']), (.5, 5))
        self.assertEqual((engine.sampling_calls[1]['temperature'], engine.sampling_calls[1]['presence_penalty']), (1.0, 1.5))

    def test_the_splice_keeps_a_literal_think_tag_as_text(self):
        """#537: the prompt is spliced as token ids, never decoded and encoded again."""
        from serve.frontend import THINK_TAGS
        head = '<|im_start|>system\n' + HIGH_EFFORT
        marked = self.tok.encode(head + '<|im_end|>\n<|im_start|>user\nquote ' + THINK_TAGS['</think>'] +
                                 ' please<|im_end|>\n<|im_start|>assistant\n<think>\n', parse_special=True)
        spliced = focused_recovery_prompt(self.tok, marked, [])
        tail = marked[len(self.tok.encode(head, parse_special=True)):]
        self.assertEqual(spliced[-len(tail):], tail)             # everything after the sentence is the same ids
        self.assertNotEqual(spliced, marked)

    def test_stop_mode_ends_the_reply_at_the_loop(self):
        engine = RecordingEngine(self.tok, [self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = "stop"
        events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 1)                   # no second pass
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertLess(events[-1][1]['completion_tokens'], 20000)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_stop_mode_ends_a_loop_written_as_one_long_word(self):
        """#1753: the word count never sees the digits, so only the tail's period ends the reply."""
        engine = RecordingEngine(self.tok, ['9^104 = ' + '58747693387' * 3000])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = "stop"
        events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 1)                   # no second pass
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertLess(events[-1][1]['completion_tokens'], 5000)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_wrap_mode_closes_the_thinking_and_the_model_answers(self):
        """Any model family: no effort sentence is needed in the prompt (DeepSeek-V4.1 has none)."""
        ids = self.tok.encode('<|im_start|>user\nSolve this unchanged task<|im_end|>\n'
                              '<|im_start|>assistant\n<think>\n', parse_special=True)
        engine = RecordingEngine(self.tok, [self.loop, 'The answer is 42.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False
        service.reasoning_loop_recovery = "wrap"
        events = list(service.run(ids, True, [], 40000, {}, threading.Event()))
        text = ''.join(getattr(e, 'text', '') or '' for kind, e in events if kind == 'event' and e.kind == 'content')
        self.assertEqual(len(engine.calls), 2)                   # the loop, then the answer
        second = self.tok.decode(engine.calls[1][0])
        self.assertTrue(second.endswith('</think>\n\n'))         # the thinking was closed as the budget closes it
        self.assertEqual(engine.calls[1][0][:len(ids)], ids)     # the prompt is untouched: the engine resumes
        self.assertIn('The answer is 42.', text)
        self.assertLess(events[-1][1]['completion_tokens'], 20000)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)

    def test_wrap_mode_is_once_a_reply(self):
        engine = RecordingEngine(self.tok, [self.loop, '<think>\n' + self.loop, 'never'])
        service = Service(engine, self.tok, None)
        service.answer_room = False
        service.reasoning_loop_recovery = "wrap"
        list(service.run(self.ids, True, [], 60000, {}, threading.Event()))
        self.assertLessEqual(len(engine.calls), 2)

    def test_disabled_is_one_pass(self):
        engine, events = self.run_case(False)
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_default_single_token_guard_does_not_detect_passage_loop(self):
        engine = RecordingEngine(self.tok, [self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        events = list(service.run(self.ids, True, [], 16384, {}, threading.Event()))
        self.assertEqual(service.repeat_stop_tokens, 256)
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertEqual(events[-1][1]['completion_tokens'], 16384)
        self.assertFalse(any(e.kind == 'content' for kind, e in events if kind == 'event'))

    def test_recovery_is_once_and_never_extends_output_limit(self):
        engine = RecordingEngine(self.tok, [self.loop, self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        events = list(service.run(self.ids, True, [], 16384, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 2)
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertEqual(events[-1][1]['completion_tokens'], 16384)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)

    def test_repeated_final_text_does_not_change_sampler_or_prompt(self):
        engine = RecordingEngine(self.tok, [self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        events = list(service.run(self.ids, False, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_missing_native_high_hint_skips_recovery(self):
        engine = RecordingEngine(self.tok, [self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        ids = self.tok.encode('<|im_start|>user\nTask<|im_end|>\n', parse_special=True)
        events = list(service.run(ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_cancel_during_reasoning_does_not_start_recovery(self):
        engine = RecordingEngine(self.tok, [self.loop, 'Unused'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        cancel = threading.Event()
        events = []
        for event in service.run(self.ids, True, [], 40000, {}, cancel):
            events.append(event)
            if event[0] == 'event':
                cancel.set()
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['finish'], 'cancel')
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_batch_status_and_history_record_recovery(self):
        engine = RecordingEngine(self.tok, [self.loop, 'Done.\n</think>\nAnswer.'])
        engine.batch = 2
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
        self.assertEqual(service.history[-1]['reasoning_recoveries'], 1)
        self.assertGreaterEqual(service.history[-1]['reasoning_repeat_coverage'], .25)
        self.assertFalse(service.status['busy'])
        self.assertEqual(service.live_reqs, {})

    def test_natural_answer_with_shared_budget_and_preserved_prefix(self):
        engine, events = self.run_case(True)
        self.assertEqual(len(engine.calls), 2)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
        self.assertEqual(events[-1][1]['finish'], 'stop')
        content = ''.join(e.text or '' for kind, e in events if kind == 'event' and e.kind == 'content')
        self.assertEqual(content, 'Complete solution.')
        head_size = len(focused_recovery_prompt(self.tok, self.ids, []))
        retained = engine.calls[1][0][head_size:]
        self.assertEqual(retained, self.tok.encode(self.loop)[:len(retained)])
        self.assertEqual(engine.calls[1][1], 40000 - len(retained))
        self.assertNotIn('</think>', self.tok.decode(engine.calls[1][0]))


if __name__ == '__main__':
    unittest.main()
