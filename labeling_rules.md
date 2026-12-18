# Labeling rules

The same rules apply to the test set (labeled by hand) and to the train set (synthetic).
The model must output exactly this JSON:

```json
{"product": "...", "problem_type": "...", "customer_request": "...", "language": "...", "reply": "..."}
```

## product
| Value | What belongs here |
|---|---|
| `groceries` | food, groceries, supermarket delivery (Arbuz etc.) |
| `home_textile` | mattress, көрпе (quilt), blanket, pillow, bed linen |
| `kitchenware` | kazan, dishes, kettle, frying pan |
| `musical_instrument` | dombra, тиек (bridge), strings, қобыз |
| `clothing_shoes` | clothes, shoes |
| `electronics` | phones, headphones, appliances |
| `cosmetics` | cosmetics, perfume |
| `kids_goods` | toys, strollers, children's clothes |
| `books` | books, textbooks, coloring books |
| `other_goods` | the product **is named** but fits no category: garlands, decor, bags, lunch boxes |
| `unspecified` | no product is named: «посылка» (parcel), «заказ» (order), «тауар» (item), complaints about the post or the app |

## problem_type
If there are several problems, choose the **main** one: the one the customer mentions first or writes the most about.

| Value | When |
|---|---|
| `damaged` | the item arrived broken, smashed, torn or scratched, i.e. damaged in delivery or packaging |
| `poor_quality` | the item is intact but bad: does not work, sounds bad, is thin, quality does not match the description |
| `wrong_item` | a different item, size, color or model was sent, or someone else's order |
| `missing_item` | something is missing: part of the order, an empty box, the parcel was lost |
| `late` | delivery takes too long, was postponed, the courier was late, status "in transit" for weeks |
| `other` | support does not answer, rudeness, money not returned, double charge, the app, prices |

Ambiguous cases:
- "I've been waiting a month and it still hasn't arrived" is `late`; `missing_item` is used only if the complaint explicitly says "lost" or "disappeared".
- "I ordered 2, 1 arrived" is `missing_item`.
- "a kids' one came instead of an adult one" is `wrong_item`.
- "I returned the item but did not get my money back" is `other`.

## customer_request
Only what the customer **explicitly asks for**. If they ask for nothing and only complain, it is `none`.
- `refund`: give the money back
- `replacement`: replace or exchange the item
- `redelivery`: deliver the missing part or finally deliver the order
- `compensation`: compensation, a discount, bonuses
- `none`: no explicit request

## language
- `kk`: the text is in Kazakh, including Kazakh typed without Kazakh letters («дурыс жасамайды») and with single Russian words such as «заказ» or «товар»
- `ru`: the text is in Russian
- `mixed`: the text has at least one full sentence or phrase in each language («Потеряли посылку, оператор жауап бермейді»)

## reply
The reply is written in the customer's language; for `mixed`, in the language of the first phrase. It is polite, makes no promises that cannot be checked, and invents no facts: no order numbers, dates or amounts.
The reply is not labeled in the test set; it is assessed by hand with the rubric: politeness, language, relevance to the problem, hallucinations.
