//! Stop strings.

/// Watches generated text for stop strings, including ones that arrive split across
/// several tokens.
///
/// Text that could be the beginning of a stop string is held back until the next
/// piece settles it, so a client never sees part of a stop string followed by nothing.
#[derive(Debug, Default)]
pub struct StopMatcher {
    stops: Vec<String>,
    held: String,
}

impl StopMatcher {
    pub fn new(stops: &[String]) -> Self {
        // An empty stop string would match everywhere.
        Self {
            stops: stops.iter().filter(|stop| !stop.is_empty()).cloned().collect(),
            held: String::new(),
        }
    }

    /// Adds a piece of text. Returns what is safe to emit, and whether a stop string
    /// was found. Once it has been found the text before it is all that is returned.
    pub fn push(&mut self, piece: &str) -> (String, bool) {
        self.held.push_str(piece);

        if let Some(at) = self.stops.iter().filter_map(|stop| self.held.find(stop.as_str())).min() {
            self.held.truncate(at);
            return (std::mem::take(&mut self.held), true);
        }

        // Hold the longest tail of the text that is the start of some stop string.
        let keep = self
            .held
            .char_indices()
            .map(|(i, _)| i)
            .find(|&i| self.stops.iter().any(|stop| stop.starts_with(&self.held[i..])))
            .unwrap_or(self.held.len());
        let rest = self.held.split_off(keep);
        (std::mem::replace(&mut self.held, rest), false)
    }

    /// The held-back text, when generation ends without a stop string.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(stops: &[&str], pieces: &[&str]) -> (Vec<String>, bool) {
        let stops: Vec<String> = stops.iter().map(|s| (*s).to_owned()).collect();
        let mut matcher = StopMatcher::new(&stops);
        let mut out = Vec::new();
        for piece in pieces {
            let (text, stopped) = matcher.push(piece);
            out.push(text);
            if stopped {
                return (out, true);
            }
        }
        out.push(matcher.finish());
        (out, false)
    }

    #[test]
    fn passes_text_through_when_nothing_matches() {
        let (out, stopped) = run(&["STOP"], &["Hello", ", ", "world"]);
        assert_eq!((out.concat().as_str(), stopped), ("Hello, world", false));
        // Nothing here looks like the start of the stop string, so nothing is delayed.
        assert_eq!(out[0], "Hello");
    }

    #[test]
    fn stops_inside_a_piece() {
        let (out, stopped) = run(&["\n\n"], &["one", " two\n\nthree"]);
        assert_eq!((out.concat().as_str(), stopped), ("one two", true));
    }

    #[test]
    fn stops_on_a_string_split_across_pieces() {
        let (out, stopped) = run(&["</answer>"], &["42", "</", "ans", "wer", ">", " trailing"]);
        assert_eq!((out.concat().as_str(), stopped), ("42", true));
        // The partial match was never emitted.
        assert_eq!(out, ["42", "", "", "", ""]);
    }

    #[test]
    fn releases_text_that_only_looked_like_a_stop_string() {
        let (out, stopped) = run(&["</answer>"], &["a <", "/b> c"]);
        assert_eq!((out.concat().as_str(), stopped), ("a </b> c", false));
        assert_eq!(out[0], "a ");
    }

    #[test]
    fn flushes_a_dangling_partial_match_at_the_end() {
        let (out, stopped) = run(&["User:"], &["bye Us"]);
        assert_eq!((out, stopped), (vec!["bye ".to_owned(), "Us".to_owned()], false));
    }

    #[test]
    fn the_earliest_of_several_stop_strings_wins() {
        let (out, stopped) = run(&["now", "bye"], &["say goodbye now"]);
        assert_eq!((out.concat().as_str(), stopped), ("say good", true));
    }

    #[test]
    fn handles_multibyte_text_and_empty_stop_strings() {
        let (out, stopped) = run(&["", "。終"], &["日本", "語。", "終わり"]);
        assert_eq!((out.concat().as_str(), stopped), ("日本語", true));
        let (out, stopped) = run(&[""], &["abc"]);
        assert_eq!((out.concat().as_str(), stopped), ("abc", false));
    }
}
