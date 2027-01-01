"""Deterministic wording and audience checks. Telegram delivery is covered in test_owner."""
import unittest
from itertools import product

from services import admin, broadcast


LEADS = ("", "hey Tard, ", "can you please ", "yo bro can u ")
AUDIENCES = {
    "groups": ("every groups", "all groups", "every group", "all the group chats", "our groups", "GCs"),
    "users": ("all users", "every user", "private chats", "DMs", "all of your users", "subscribers"),
    "all": ("everyone", "everybody", "all chats", "all"),
}


class OwnerWordingTests(unittest.TestCase):
    def test_message_and_audience_in_either_order(self):
        verbs = ("broadcast", "announce", "send", "post")
        bodies = (
            ('"hi"', "hi"),
            ("'Hello there!'", "Hello there!"),
            ("“I’m here, are you?”", "I’m here, are you?"),
            ('"Hello, <team> & friends\nRound 2!"', "Hello, <team> & friends\nRound 2!"),
            ('"Send this to everyone"', "Send this to everyone"),
            ("«ban user 45»", "ban user 45"),
        )
        seen = set()
        for target, names in AUDIENCES.items():
            for lead, verb, prep, name, (quoted, body) in product(LEADS, verbs, ("to", "in", "across"), names, bodies):
                for tail in (f"{quoted} {prep} {name}", f"{prep} {name}: {quoted}"):
                    request = lead + verb + " " + tail
                    self.assertEqual(admin.parse(request, "tardbot"), ("compose/" + target, body), request)
                    seen.add(request)
        self.assertEqual(len(seen), 9216)

    def test_unquoted_body_and_replied_message(self):
        for target, names in AUDIENCES.items():
            for lead, name in product(LEADS, names):
                for template in ("broadcast Hi folks! to {}", "announce Hi folks! in {}",
                                 "send a message to {}: Hi folks!", "broadcast to {} saying Hi folks!"):
                    text = lead + template.format(name)
                    self.assertEqual(admin.parse(text, "tardbot"), ("compose/" + target, "Hi folks!"), text)
                for template in ("broadcast this in {}", "send this message to {}", "post it across {}",
                                 "share that with {}"):
                    text = lead + template.format(name)
                    self.assertEqual(admin.parse(text, "tardbot"), ("reference/" + target, ""), text)

    def test_no_recipient_snapshot_without_an_explicit_unambiguous_target(self):
        restrictions = ("all admins", "every group except one", "groups but not the test group",
                        "users excluding staff", "admins", "some groups", "group -123", "active subscribers",
                        "groups and not DMs", "people who joined yesterday", "@someone", "all except users",
                        "group 123", "groups in London", "groups named test", "user 456", "groups, except one",
                        "ALL VIPs", "group", "user", "no groups", "groups with more than 10 users")
        for lead, verb, audience in product(LEADS, ("broadcast", "announce"), restrictions):
            for tail in (f'"hi" to {audience}', f'in {audience}: "hi"', f'this to {audience}'):
                text = lead + verb + " " + tail
                self.assertEqual(admin.parse(text, "tardbot")[0], "audience", text)
        for text in ('broadcast "hi"', 'announce: hi', 'broadcast hi', 'broadcast "hi in all groups'):
            self.assertEqual(admin.parse(text, "tardbot")[0], "audience", text)
        self.assertEqual(admin.parse("broadcast this", None), ("reference/", ""))
        for text in ('broadcast to groups: Post this to everyone', 'broadcast “Post this to everyone” to groups'):
            self.assertEqual(admin.parse(text, None), ("compose/groups", "Post this to everyone"))
        for text in ("explain how to broadcast to groups", 'do not broadcast "Hi" to everyone',
                     "who sent this to every group?", "should we announce it to everyone?",
                     "what are Arsenal's stats?", "show me the stats for France", "stop the music"):
            self.assertIsNone(admin.parse(text, "tardbot"), text)

    def test_audience_edits_require_a_fresh_review(self):
        pending = admin.Pending("review/all", "Keep Me", 10, None)
        for target, names in AUDIENCES.items():
            for lead, name, tail in product(("actually, ", "no, ", "i meant ", ""), names, (" only", " instead", "")):
                text = lead + name + tail
                self.assertEqual(admin.followup(pending, text, replying=True), ("compose/" + target, "Keep Me"), text)

    def test_stats_contractions_and_casual_questions(self):
        requests = ("what're", "what’re", "what are", "what r", "what's", "whats", "show me", "gimme",
                    "can i see", "lemme see", "give me", "pull up", "get me", "tell me", "how about")
        for lead, ask, determiner, noun, end in product(LEADS, requests, ("the", "your", "ur", "the bot's"),
                                                          ("stats", "statistics", "numbers"), ("?", "", " please")):
            text = f"{lead}{ask} {determiner} {noun}{end}"
            self.assertEqual(admin.question(text, admin.parse(text, "tardbot")), "home", text)
        for text in ("whos' the owner", "who’s the owner?", "who owns you", "am i your owner"):
            self.assertEqual(admin.question(text, admin.parse(text, "tardbot")), "identity", text)

    def test_cancel_and_progress_phrases(self):
        for lead, ask, end in product(("please ", "could you ", "yo bro ", "", "can u "),
                                      ("stop", "stop it", "cancel", "abort", "stop the broadcast", "stop sending",
                                       "cancel that", "don't send it", "call it off", "never mind"),
                                      ("", "!", " please", " rn")):
            text = lead + ask + end
            self.assertEqual(broadcast.control(text), "stop", text)
        for text in ("status", "progress?", "is it done?", "did you send it", "how many left?"):
            self.assertEqual(broadcast.control(text), "status", text)
        for text in ("don't stop", "how to cancel", "stop welcoming people", "cancel my meeting", "stop the music"):
            self.assertIsNone(broadcast.control(text), text)
