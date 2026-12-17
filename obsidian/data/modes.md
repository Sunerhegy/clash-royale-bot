---
# generiert von main.py --publish – Struktur im Modul-Code ändern
schema_version: 1
id_column: id
label_column: name
---

# Spielmodi

Eine Zeile je Modul in `modules/` (art `modus` = in der Reihenfolge, `einstellung` = nur Einstellungen). `accounts` = wo das Modul laufen darf (fest im Code). Zeilen werden nie gelöscht – entfernte Module stehen als `abgelaufen` da.

| id | name | art | accounts | description |
| --- | --- | --- | --- | --- |
| rewards | Belohnungen einsammeln | modus | alle | Sammelt Pass-, Kronen- und Event-Belohnungen zwischen zwei Spielen ein. Kauft nie etwas. |
| requests | Karten anfordern | modus | alle | Im Clan Karten anfordern (Karte je Account: request_card in config.local.json). |
| clan_war | Clan-Krieg | modus | alle | Clan-Krieg: offene Kriegskämpfe spielen (nur freie Decks, kostet keine Pokale). |
| ladder | Pokalspiele | modus | ladder | Spielt Pokalspiele (Ladder) mit der lernenden KI; in der Lobby zuerst Anfrage und Clan-Krieg. |
| merge | Merge-Modus | modus | merge | Spielt Merge-Modus auf Merge-Accounts (nie Pokalspiele). |
| training | Lernen und Erkennung | einstellung | alle | Wie die Pokal-KI lernt und was sie zur Erkennung lädt (nur Pokal-Accounts). |
