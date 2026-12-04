use anyhow::{Result, ensure};
use keryx_verifiable_inference::decision::{
    DecisionAnswer, DecisionOption, DecisionRequest, MAX_OPTIONS, QuestionType,
};
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum DecisionKind {
    Choice,
    Score,
    YesNo,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct OptionInput {
    key: Zeroizing<String>,
    #[serde(default)]
    description: Zeroizing<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DecisionInput {
    #[serde(rename = "type")]
    kind: DecisionKind,
    state: Zeroizing<String>,
    #[serde(default)]
    instructions: Zeroizing<String>,
    options: Vec<OptionInput>,
}

impl DecisionInput {
    pub(crate) fn text_parts(&self) -> impl Iterator<Item = &str> {
        [self.state.as_str(), self.instructions.as_str()]
            .into_iter()
            .chain(
                self.options
                    .iter()
                    .flat_map(|option| [option.key.as_str(), option.description.as_str()]),
            )
    }

    pub(crate) fn encode(&self, max_prompt: usize) -> Result<Zeroizing<Vec<u8>>> {
        ensure!(
            !self.options.is_empty() && self.options.len() <= MAX_OPTIONS,
            "provide 1 to {MAX_OPTIONS} decision options"
        );
        let kind = match self.kind {
            DecisionKind::Choice => {
                ensure!(
                    self.options.iter().all(|option| !option.key.is_empty()),
                    "choice options require a key"
                );
                QuestionType::Choice
            }
            DecisionKind::Score => {
                ensure!(
                    self.options
                        .iter()
                        .all(|option| !option.description.is_empty()),
                    "score options require a description"
                );
                QuestionType::Score
            }
            DecisionKind::YesNo => {
                ensure!(
                    self.options.len() == 2
                        && *self.options[0].key == "false"
                        && *self.options[1].key == "true",
                    "yes_no options must be ordered false, then true"
                );
                QuestionType::Noul
            }
        };
        let option_bytes: usize = self
            .options
            .iter()
            .map(|option| {
                // Four bytes for wire lengths and a margin for the model's option template.
                8 + option.key.len() + option.description.len()
            })
            .sum();
        ensure!(
            15 + self.state.len() + self.instructions.len() + option_bytes <= max_prompt,
            "the decision must fit the model's context"
        );
        let request = DecisionRequest {
            kind,
            state: self.state.to_string(),
            instructions: self.instructions.to_string(),
            options: self
                .options
                .iter()
                .map(|option| DecisionOption {
                    key: option.key.to_string(),
                    description: option.description.to_string(),
                })
                .collect(),
        };
        Ok(Zeroizing::new(request.encode()))
    }
}

#[derive(Serialize)]
pub(crate) struct DecisionResult {
    selected_index: usize,
    positions: Vec<u32>,
    scores: Vec<f32>,
}

impl DecisionResult {
    pub(crate) fn decode(body: &[u8]) -> Option<Self> {
        let DecisionAnswer { positions, scores } = DecisionAnswer::decode(body)?;
        if scores.iter().any(|score| !score.is_finite()) {
            return None;
        }
        let mut selected_index = 0;
        for index in 1..scores.len() {
            if scores[index] > scores[selected_index] {
                selected_index = index;
            }
        }
        Some(Self {
            selected_index,
            positions,
            scores,
        })
    }
}
