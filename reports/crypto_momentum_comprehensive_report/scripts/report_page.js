// Enlarged charts. The browser's own dialog gives Escape, focus and keyboard scrolling.
const box = document.querySelector('dialog'), big = box.querySelector('img'), label = box.querySelector('span');
let opener;
document.querySelectorAll('.zoom').forEach(button => button.addEventListener('click', () => {
  const chart = button.querySelector('img');
  opener = button;
  big.src = chart.src;
  big.alt = chart.alt;
  label.textContent = button.closest('figure').querySelector('figcaption strong').textContent.replace('.', '');
  box.showModal();
  box.querySelector('.view').scrollTo(0, 0);
}));
box.querySelector('button').addEventListener('click', () => box.close());
box.addEventListener('close', () => {
  big.removeAttribute('src');
  opener.focus({preventScroll: true});
});

// Shows a cue while a table or chart runs past its right edge.
function cue(view) {
  const spare = view.scrollWidth - view.clientWidth;
  view.parentElement.parentElement.classList.toggle('wide', spare > 4);
  view.parentElement.classList.toggle('more', spare - view.scrollLeft > 4);
}
const sizes = new ResizeObserver(changes => changes.forEach(change => cue(change.target.closest('.table-wrap, .chart-scroll'))));
document.querySelectorAll('.scroller > *').forEach(view => {
  view.addEventListener('scroll', () => cue(view), {passive: true});
  sizes.observe(view);
  sizes.observe(view.firstElementChild);
});

// Print all appendix chapters and leave the reader's open chapters alone.
const openedForPrint = new Set();
addEventListener('beforeprint', () => {
  document.querySelectorAll('#appendix details:not([open])').forEach(chapter => {
    openedForPrint.add(chapter);
    chapter.open = true;
  });
});
addEventListener('afterprint', () => {
  openedForPrint.forEach(chapter => { chapter.open = false; });
  openedForPrint.clear();
});

// Marks the current section in the side navigation.
const links = [...document.querySelectorAll('nav a')];
const parts = links.map(link => document.getElementById(link.hash.slice(1)));
function mark() {
  const atEnd = innerHeight + scrollY >= document.documentElement.scrollHeight - 4;
  const now = atEnd ? parts.length - 1 : parts.filter(part => part.getBoundingClientRect().top < 160).length - 1;
  links.forEach((link, i) => {
    link.classList.toggle('here', i === now);
    if (i === now) link.setAttribute('aria-current', 'true'); else link.removeAttribute('aria-current');
  });
}
addEventListener('scroll', mark, {passive: true});
mark();
