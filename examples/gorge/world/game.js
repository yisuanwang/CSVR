import { drawSeat } from './world.js';

const actions = [];
let seat = 0;
let frame = 0;
const status = document.querySelector('#status');
document
  .querySelectorAll('[data-action]')
  .forEach((button) => button.addEventListener('click', () => actions.push(button.dataset.action)));
document.querySelector('#view').onclick = () => {
  seat = 1 - seat;
};
document.querySelector('#restart').onclick = () => location.reload();

function tick() {
  const { state } = window.liveGorge(frame++, actions.splice(0), false);
  drawSeat(state, seat);
  const last = state.events.filter((e) => e.type !== 'native_contact').at(-1);
  const bridge = state.traversable
    ? 'Bridge seated'
    : state.releasedAt >= 0
      ? 'Bridge in motion'
      : 'Bridge raised';
  status.textContent = ['Player ' + (seat ? 'B' : 'A'), bridge, last?.type]
    .filter(Boolean)
    .join(' · ');
}
// Manual playback lets external controllers deliver a new action before every source frame.
if (!new URLSearchParams(location.search).has('manual')) {
  tick();
  setInterval(tick, 1000 / 24);
} else {
  status.textContent = 'Waiting for a controller';
}
