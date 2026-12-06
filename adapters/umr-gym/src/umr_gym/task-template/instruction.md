# Reconstruct a reaction mechanism with the UMR executor

Find the sequence of elementary steps that turns the starting inventory below into the recorded product.
Write each step as electron moves and submit it with the `umr` command in the terminal. The executor checks
every step (bonding, electron count, charge, atom balance) and either accepts it and prints the next state,
or rejects it and prints the failed check.

## Reaction

- Name: {{name}}
- Recorded reactants: `{{reactants}}`
- Conditions: `{{conditions}}`
- Recorded product: `{{product}}`

## Starting inventory

The executor starts from this Lewis structure. Every command refers to these atom numbers, which never
change. The inventory can include reagents, counterions and presumed workup material (for example water)
that the record does not list. In the SMILES, `:n` is the atom number; the atom table lists attached
hydrogens (H), lone pairs (lp) and formal charge.

```
{{initial_state}}
```
{{phases}}
## The `umr` command

| Command | Effect |
|---|---|
| `umr show` | Print the current state and whether the recorded product is present. |
| `umr step '<moves>' [options]` | Apply one elementary step. Prints `ACCEPTED` and the new state, or `REJECTED` and the reason (state unchanged). |
| `umr undo` | Revert the last accepted step. |
| `umr route` | List the accepted steps. |

Electron moves, separated by `;`, all belong to one elementary step and are checked together:

- `PAIR(a,b)`: a lone pair on atom a forms a new bond a–b.
- `SPLIT(a,b->t)`: the bond a–b breaks and its electron pair goes to atom t (a or b).
- `SHIFT(a,b,c)`: the electron pair of bond a–b moves to form bond b–c.
- `FISHHOOK(source,destination)`: a one-electron move, for radical steps.

Example: `umr step 'PAIR(1,2); SPLIT(2,3->3)' --type SN2`

Options of `umr step`:

- `--type T`: event type, default `POLAR`. Others: `PROTON_TRANSFER`, `SN2`, `E2`, `E1_IONIZATION`,
  `E1_ELIMINATION`, `E1CB_DEPROTONATION`, `E1CB_ELIMINATION`, `CARBONYL_ADDITION`, `HETEROLYSIS`,
  `COORDINATION`, `PERICYCLIC`, `SET`.
- `--bind role=atom,...`: role bindings that typed events check, e.g. `--bind acid=37,base=18,hydrogen=38`.
  A role with several atoms uses `/`: `--bind diene=1/2/3/4,dienophile=22/23`.
- `--event NAME --roles role=atom,...`: a named general event (for example an organometallic or hydride
  step); the executor compiles its moves from the roles, so moves can be omitted.
- `--template ID --region a,b,...`: a pericyclic template (for example `DA_4_2`) over the listed atoms;
  add `--reverse` for the retro direction.
- `--rule NAME`: a rule template, e.g. `LEWIS_ASSOCIATION` or `LEWIS_DISSOCIATION` with `--bind donor=..,metal=..`.
- `--geometry kind:atoms:orientation:reference_atoms`: a stereochemical outcome of the step, e.g.
  `--geometry tetrahedral_addition:4:CCW:3,5,23`. Repeat for several stereocenters.
- `--phase ID`: switch to a later phase (see above).

## Rules and scoring

- You have at most {{budget}} `umr` calls. Only accepted steps count; they are saved in `/app/route.json`.
  Do not edit that file by hand: the grader rebuilds every step from it and rejects anything else.
- Stop once `umr show` reports the recorded product as present with matching stereochemistry. A later
  step that destroys the product makes the route fail.
- The grader replays your route from the starting inventory in a fresh environment. Full credit requires
  that every step executes, that the final state contains the recorded product (constitution and, where
  the product specifies it, stereochemistry), and that the route passes through the reference
  intermediates in order. Otherwise the score is a quarter of each part that is satisfied: executing to
  the product, and the fraction of reference intermediates reached in order.
