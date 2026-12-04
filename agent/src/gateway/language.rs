use regex::Regex;
use std::sync::LazyLock;

const REPLY_IN: &[(&str, &str)] = &[
    ("fr", "Réponds en français."),
    ("en", "Reply in English."),
    ("es", "Responde en español."),
    ("de", "Antworte auf Deutsch."),
    ("it", "Rispondi in italiano."),
    ("pt", "Responda em português."),
    ("nl", "Antwoord in het Nederlands."),
    ("pl", "Odpowiedz po polsku."),
    ("tr", "Türkçe yanıt ver."),
    ("id", "Jawab dalam bahasa Indonesia."),
    ("vi", "Hãy trả lời bằng tiếng Việt."),
    ("ru", "Отвечай на русском языке."),
    ("uk", "Відповідай українською мовою."),
    ("zh", "请用中文回答。"),
    ("ja", "日本語で答えてください。"),
    ("ko", "한국어로 답변해 주세요."),
    ("ar", "أجب باللغة العربية."),
    ("fa", "به فارسی پاسخ بده."),
    ("ur", "اردو میں جواب دیں۔"),
    ("he", "ענה בעברית."),
    ("th", "ตอบเป็นภาษาไทย"),
    ("hi", "हिंदी में उत्तर दें।"),
    ("el", "Απάντησε στα ελληνικά."),
];

#[rustfmt::skip]
const STOPWORDS: &[(&str, &[&str])] = &[
    ("fr", &["le", "la", "les", "un", "une", "des", "du", "de", "et", "est", "je", "tu", "il", "elle", "nous", "vous", "que", "qui", "quoi", "pour", "pas", "sur", "dans", "avec", "ce", "ça", "ca", "mon", "ton", "moi", "toi", "salut", "bonjour", "merci", "combien", "comment", "pourquoi", "quel", "quelle", "aussi", "mais", "ou", "où", "c'est", "j'ai", "tu as", "peux", "donne", "explique"]),
    ("en", &["the", "a", "an", "and", "is", "are", "was", "i", "you", "he", "she", "we", "they", "what", "who", "how", "why", "which", "for", "not", "on", "in", "with", "this", "that", "my", "your", "me", "hi", "hello", "thanks", "please", "can", "could", "do", "does", "give", "tell", "of", "to", "it's", "what's"]),
    ("es", &["el", "la", "los", "las", "un", "una", "y", "es", "son", "yo", "tú", "usted", "qué", "quién", "cómo", "por", "para", "no", "en", "con", "este", "esta", "mi", "hola", "gracias", "cuánto", "cuál", "puedes", "dame", "pero", "también", "del", "al"]),
    ("de", &["der", "die", "das", "ein", "eine", "und", "ist", "sind", "ich", "du", "sie", "wir", "was", "wer", "wie", "warum", "für", "nicht", "auf", "mit", "dieser", "mein", "dein", "hallo", "danke", "bitte", "kannst", "gib", "aber", "auch", "von", "zu", "den", "dem", "los", "heute", "gibt", "es", "wo", "wann", "welche", "ist", "geht", "kostet"]),
    ("it", &["il", "lo", "la", "gli", "le", "un", "una", "e", "è", "sono", "io", "tu", "lui", "noi", "voi", "che", "chi", "come", "perché", "per", "non", "su", "con", "questo", "mio", "ciao", "grazie", "quanto", "puoi", "dammi", "ma", "anche", "del", "della", "cosa", "sta", "succede", "oggi", "dove", "quando", "c'è", "qual", "sei"]),
    ("pt", &["o", "a", "os", "as", "um", "uma", "e", "é", "são", "eu", "você", "ele", "nós", "que", "quem", "como", "por", "para", "não", "em", "com", "este", "meu", "olá", "oi", "obrigado", "obrigada", "quanto", "pode", "mas", "também", "do", "da", "no", "na"]),
    ("nl", &["de", "het", "een", "en", "is", "zijn", "ik", "jij", "je", "hij", "wij", "wat", "wie", "hoe", "waarom", "voor", "niet", "op", "met", "deze", "mijn", "hallo", "dank", "bedankt", "kun", "geef", "maar", "ook", "van"]),
    ("pl", &["i", "jest", "są", "ja", "ty", "on", "my", "co", "kto", "jak", "dlaczego", "dla", "nie", "na", "w", "z", "ten", "mój", "cześć", "dziękuję", "ile", "możesz", "ale", "też", "się", "czy"]),
    ("tr", &["ve", "bir", "bu", "ne", "kim", "nasıl", "neden", "için", "değil", "ile", "benim", "senin", "merhaba", "teşekkürler", "lütfen", "kaç", "ama", "da", "de", "mi", "mı", "nedir"]),
    ("id", &["dan", "yang", "ini", "itu", "saya", "aku", "kamu", "anda", "apa", "siapa", "bagaimana", "kenapa", "untuk", "tidak", "di", "ke", "dari", "dengan", "halo", "terima", "kasih", "berapa", "bisa", "tapi", "juga", "adalah"]),
    ("vi", &["và", "là", "của", "có", "không", "tôi", "bạn", "anh", "chị", "gì", "ai", "như", "thế", "nào", "tại", "sao", "cho", "với", "này", "đó", "xin", "chào", "cảm", "ơn", "bao", "nhiêu", "được", "những", "các"]),
];

static WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\p{L}']+").unwrap());
static VI_MARKS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)[ạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹđ]").unwrap());

fn count_in(text: &str, ranges: &[(char, char)]) -> usize {
    text.chars()
        .filter(|c| ranges.iter().any(|(lo, hi)| (lo..=hi).contains(&c)))
        .count()
}

fn count_of(text: &str, set: &str) -> usize {
    text.chars().filter(|c| set.contains(*c)).count()
}

fn detect(text: &str) -> Option<&'static str> {
    let mut units = 0;
    let t: String = text
        .chars()
        .take_while(|c| {
            units += c.len_utf16();
            units <= 2_000
        })
        .collect();
    let t = t.as_str();
    if count_in(t, &[('\u{3040}', '\u{30ff}')]) >= 2 {
        return Some("ja");
    }
    if count_in(t, &[('\u{ac00}', '\u{d7af}')]) >= 2 {
        return Some("ko");
    }
    if count_in(t, &[('\u{4e00}', '\u{9fff}')]) >= 2 {
        return Some("zh");
    }
    if count_in(t, &[('\u{600}', '\u{6ff}')]) >= 3 {
        if count_of(t, "ےٹڈڑںھ") >= 1 {
            return Some("ur");
        }
        if count_of(t, "پچژگکی") >= 1 {
            return Some("fa");
        }
        return Some("ar");
    }
    for (lang, lo, hi) in [
        ("he", '\u{590}', '\u{5ff}'),
        ("th", '\u{e00}', '\u{e7f}'),
        ("hi", '\u{900}', '\u{97f}'),
        ("el", '\u{370}', '\u{3ff}'),
    ] {
        if count_in(t, &[(lo, hi)]) >= 3 {
            return Some(lang);
        }
    }
    if count_in(t, &[('\u{400}', '\u{4ff}')]) >= 3 {
        return Some(if count_of(t, "іїєґІЇЄҐ") >= 1 {
            "uk"
        } else {
            "ru"
        });
    }
    let lower = t.to_lowercase();
    let words: Vec<&str> = WORD.find_iter(&lower).map(|m| m.as_str()).collect();
    if words.is_empty() {
        return None;
    }
    if VI_MARKS.find_iter(t).count() >= 2 {
        return Some("vi");
    }
    let mut scores: Vec<(&str, usize)> = STOPWORDS
        .iter()
        .map(|(lang, list)| (*lang, words.iter().filter(|w| list.contains(w)).count()))
        .collect();
    scores.sort_by_key(|score| std::cmp::Reverse(score.1));
    let (best, second) = (scores[0], scores[1]);
    (best.1 > 0 && best.1 != second.1).then_some(best.0)
}

/// One line asking for a reply in the message's language, written in it; empty when unsure.
pub(super) fn reply_line(text: &str) -> &'static str {
    detect(text)
        .and_then(|lang| REPLY_IN.iter().find(|(code, _)| *code == lang))
        .map_or("", |(_, line)| line)
}
