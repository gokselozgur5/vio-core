#!/usr/bin/env bash
# Reads pull request text on standard input. GitHub closes an issue at the merge
# for any closing keyword before its number, whatever the sentence says, so such
# a keyword is allowed only on a line of its own.
set -euo pipefail

ref='(#|gh-|[[:alnum:]_.-]+/[[:alnum:]_.-]+#|https?://github\.com/[[:alnum:]_.-]+/[[:alnum:]_.-]+/issues/)[0-9]+'
keyword="(close[sd]?|fix(e[sd])?|resolve[sd]?):?[[:space:]]+$ref"
anywhere="(^|[^[:alnum:]])$keyword"
own_line="^[[:space:]]*$keyword[[:space:]]*\.?[[:space:]]*$"

text=$(tr -d '\r')
# grep exits with 1 when it selects nothing; any higher status is a real error.
found=$(grep -iE "$anywhere" <<<"$text") || [[ $? -eq 1 ]]
bad=$(grep -viE "$own_line" <<<"$found") || [[ $? -eq 1 ]]

if [[ -n "$bad" ]]; then
  echo '::error::Put a closing keyword and its issue number on a line of their own, such as "Closes #12", or remove the keyword.'
  printf '%s\n' "$bad"
  exit 1
fi
