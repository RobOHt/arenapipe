import './styles.css';
import { showBenchmarks } from './benchmarks';
import { wireChecker } from './checker';
import { formatBytes, formatCount, momentCost } from './cost';
import { supports } from './decode';
import { Footage, type Play, type Trial } from './footage';
import { DecodeMap } from './map';
import { Player } from './player';
import { Ring } from './ring';

const START = { camera: 27, moment: 42 };
/** The middle of the action, for the ring. Same track as tools/track.json. */
const ACTION: [number, number] = [10, 0.6];

const $ = <T extends Element = HTMLElement>(id: string) => document.getElementById(id) as unknown as T;

async function main(): Promise<void> {
  showBenchmarks($('benchmarks'));
  wireChecker($('drop'), $<HTMLInputElement>('files'), $('drop-note'), $('report'));

  const res = await fetch('/play/play.json');
  if (!res.ok) throw new Error(`the footage list came back with ${res.status}`);
  const play = (await res.json()) as Play;
  const footage = new Footage(play, `/play/${play.files}/`);
  if (!(await supports(footage.stream))) {
    showVideoInstead();
    return;
  }

  const when = $<HTMLInputElement>('when');
  const busy = $('busy');
  const hint = $('hint');
  const playButton = $('play');
  const touched = () => hint.classList.add('gone');

  const map = new DecodeMap($<HTMLCanvasElement>('map'), play.cameras, play.moments, play.window, (camera, moment, done) => {
    touched();
    player.seek(moment, !done, camera);
  });
  const ring = new Ring($<SVGSVGElement>('ring'), play.rig, ACTION, (camera) => {
    touched();
    player.turn(camera);
  });
  const player = new Player($<HTMLCanvasElement>('screen'), footage, map, START, {
    onView: ({ camera, moment, playing }) => {
      ring.point(camera);
      when.value = String(moment);
      const second = (play.firstSecond + moment / play.fps).toFixed(2);
      when.setAttribute('aria-valuetext', `${second} seconds`);
      $('where').textContent = `Camera ${camera + 1} of ${play.cameras}`;
      $('clock').textContent = `${second} s`;
      $('cost').textContent = formatCount(momentCost(moment, play.window, play.cameras));
      playButton.textContent = playing ? 'Freeze' : 'Play';
    },
    onBusy: (is) => (busy.hidden = !is),
    onError: (e) => {
      console.error(e);
      busy.textContent = "That didn't load. Check the connection and try again.";
      busy.hidden = false;
    },
  });

  when.max = String(play.moments - 1);
  when.addEventListener('input', () => (touched(), player.seek(Number(when.value), true)));
  when.addEventListener('change', () => player.seek(Number(when.value)));
  playButton.addEventListener('click', () => (touched(), player.togglePlay()));
  $('screen').addEventListener('pointerdown', touched);
  $('screen').addEventListener('keydown', touched);

  wireTrials(play, footage, player);
  Object.assign(window, { arenapipe: { player, map, footage } });

  player.seek(START.moment);
  const waitForFirst = setInterval(() => {
    if (!footage.picture(START.camera, START.moment)) return;
    clearInterval(waitForFirst);
    if (!hint.classList.contains('gone')) player.swing();
  }, 60);
}

function wireTrials(play: Play, footage: Footage, player: Player): void {
  const buttons = [...document.querySelectorAll<HTMLButtonElement>('.trial button')];
  const table = $('results');
  const verdict = $('verdict');
  const latest: Partial<Record<Trial['how'], Trial>> = {};
  let last: Trial | null = null;

  const size = (how: Trial['how']) => {
    const each = Array.from({ length: play.moments }, (_, m) =>
      how === 'moment'
        ? play.momentBytes[m]!
        : Array.from({ length: play.cameras }, (_, c) => footage.need(c, m).bytes).reduce((a, b) => a + b, 0));
    return each.reduce((a, b) => a + b, 0) / each.length;
  };
  $('cost-cameras').textContent = `about ${formatBytes(size('cameras'))}`;
  $('cost-moment').textContent = `about ${formatBytes(size('moment'))}`;

  const show = () => {
    const body = table.querySelector('tbody')!;
    body.replaceChildren(
      ...(['cameras', 'moment'] as const).flatMap((how) => {
        const t = latest[how];
        if (!t) return [];
        const row = document.createElement('tr');
        const name = document.createElement('th');
        name.scope = 'row';
        name.textContent = how === 'cameras' ? 'Cameras' : 'Moment';
        const cells = [formatCount(t.decoded), formatCount(t.used), formatBytes(t.bytes), `${formatCount(t.decodeMs)} ms`];
        row.append(name, ...cells.map((text) => Object.assign(document.createElement('td'), { textContent: text })));
        return [row];
      }),
    );
    table.hidden = false;
    const { cameras, moment } = latest;
    if (cameras && moment && cameras.moment === moment.moment) {
      verdict.textContent = `Same 36 pictures. The camera files needed ${formatCount(cameras.decoded)} decoded frames and the moment file needed ${moment.decoded}.`;
    } else {
      verdict.textContent = 'Now get the same moment the other way.';
    }
  };

  for (const button of buttons) {
    button.addEventListener('click', async () => {
      const how = button.dataset.how as Trial['how'];
      $('hint').classList.add('gone');
      // The second way gets the moment the first way got, so the two can be compared.
      const again = last && last.how !== how && latest[how]?.moment !== last.moment;
      const moment = again ? last!.moment : Math.floor(Math.random() * play.moments);
      for (const b of buttons) b.disabled = true;
      const result = await player.trial(how, moment);
      for (const b of buttons) b.disabled = false;
      if (!result) return;
      if (!again) delete latest[how === 'cameras' ? 'moment' : 'cameras'];
      latest[how] = last = result;
      show();
    });
  }
}

/** Browsers without a video decoder for scripts get a recording of the same swing. */
function showVideoInstead(): void {
  const video = document.createElement('video');
  Object.assign(video, { muted: true, loop: true, playsInline: true, controls: true, poster: '/card.jpg', src: '/swing.mp4' });
  $('screen').replaceWith(video);
  $('hint').hidden = true;
  document.querySelector<HTMLElement>('.timeline')!.hidden = true;
  const desk = document.querySelector<HTMLElement>('.desk')!;
  desk.replaceChildren(Object.assign(document.createElement('p'), {
    textContent: "This browser can't hand single video frames to a page, so here is a recording. In a recent Chrome, Edge, Safari or Firefox you can walk round the play yourself.",
  }));
}

main().catch((e) => {
  console.error(e);
  const busy = $('busy');
  busy.textContent = "The footage didn't load. Reloading the page usually fixes it.";
  busy.hidden = false;
});
