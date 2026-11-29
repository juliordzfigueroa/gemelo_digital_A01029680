// Clock of the loop mode: replays what the sensors measured.
//
// Written like the loop of a game. While the clock plays, requestAnimationFrame
// calls updateFrame() on every frame with the time since the last one; every
// second of real time update() moves the clock one step of the data, 5
// minutes, and draw() asks the API how the building was at that moment and
// fills the table. At the end of what was measured the clock goes back to the
// moment it started from, which is the loop; it only stops when the user
// presses pause.
//
// The viewer imports this file only when the user picks the loop mode, so the
// free mode never downloads it.
//
// Times travel as the API writes them, "2026-10-05T15:35:00", with no time
// zone. They are read and written as UTC so the browser's own zone never
// enters the arithmetic.

const TICK_MS = 1000; // real time per step of the clock
const DAYS = ["dom", "lun", "mar", "mié", "jue", "vie", "sáb"];
const MONTHS = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"];

const $id = (id) => document.getElementById(id);

export class ReplayClock {
	constructor(onLoop) {
		this.onLoop = onLoop;       // called with a sentence when the clock goes back to its start
		this.first = null;          // first and last measured moment (ms)
		this.last = null;
		this.stepMs = 0;            // one step of the data
		this.start = null;          // where the clock started, and where it goes back to
		this.time = null;           // the time on the clock
		this.paused = true;
		this.elapsed = 0;           // real time since the last step
		this.frameStart = undefined;
		this.loading = false;       // a /replay/state request is on its way
		this.rooms = [];            // the spaces at the time of the table
		this.floor = null;          // the floor whose spaces the table shows
	}

	// Show the clock; the first time, ask the API which moments there are.
	async open() {
		$id("clock").hidden = false;
		if (this.time === null) {
			const range = await (await fetch("/replay/range")).json();
			if (!range.first) {
				$id("clock-time").textContent = "Sin datos medidos";
				return;
			}
			this.first = parse(range.first);
			this.last = parse(range.last);
			this.stepMs = range.step_min * 60_000;
			this.start = this.time = parse(range.start);
			this.setup();
		}
		this.draw();
	}

	// Hide the clock when the user changes to the free mode.
	close() {
		this.pause();
		$id("clock").hidden = true;
	}

	// The time on the clock as the API reads it; /chat takes it as "now".
	now() {
		return this.time === null ? null : apiTime(this.time);
	}

	setup() {
		const input = $id("clock-start");
		input.min = apiTime(this.first).slice(0, 16);
		input.max = apiTime(this.last).slice(0, 16);
		input.value = apiTime(this.start).slice(0, 16);
		input.addEventListener("change", () => {
			if (!input.value) return;
			// Onto the 5-minute grid of the data, and inside what was measured.
			const picked = Math.round(parse(input.value) / this.stepMs) * this.stepMs;
			this.start = this.time = Math.min(Math.max(picked, this.first), this.last);
			this.draw();
		});
		$id("clock-play").addEventListener("click", () => (this.paused ? this.play() : this.pause()));
		$id("clock-restart").addEventListener("click", () => {
			this.time = this.start;
			this.draw();
		});
		$id("clock-floor").addEventListener("change", (event) => {
			this.floor = Number(event.target.value);
			this.drawTable();
		});
	}

	play() {
		this.paused = false;
		this.elapsed = 0;
		this.frameStart = undefined;
		$id("clock-play").textContent = "⏸ Pausar";
		requestAnimationFrame((t) => this.updateFrame(t));
	}

	pause() {
		this.paused = true;
		$id("clock-play").textContent = "▶ Continuar";
	}

	// Called on every frame while the clock plays, like updateCanvas in a game.
	updateFrame(frameTime) {
		if (this.paused) return; // stops the loop until play() starts it again
		if (this.frameStart === undefined) this.frameStart = frameTime;
		// A hidden tab gets no frames; when it comes back, that counts as
		// one step, not as the hundreds it missed.
		const deltaTime = Math.min(frameTime - this.frameStart, TICK_MS);
		this.frameStart = frameTime;
		this.update(deltaTime);
		requestAnimationFrame((t) => this.updateFrame(t));
	}

	update(deltaTime) {
		this.elapsed += deltaTime;
		if (this.elapsed < TICK_MS) return;
		this.elapsed -= TICK_MS;
		this.step();
		this.draw();
	}

	// Five minutes forward; past the last measured moment, back to the start.
	step() {
		this.time += this.stepMs;
		if (this.time > this.last) {
			this.time = this.start;
			this.onLoop(`Se acabó lo medido (${spoken(this.last)}); el reloj volvió a ${spoken(this.start)}.`);
		}
	}

	// The time on the clock, and the table of the spaces at that time.
	async draw() {
		$id("clock-time").textContent = spoken(this.time);
		if (this.loading) return; // the previous answer has not arrived yet
		this.loading = true;
		const at = this.time;
		try {
			const r = await fetch(`/replay/state?at=${apiTime(at)}`);
			this.rooms = (await r.json()).rooms;
			this.drawTable();
		} catch (e) {
			$id("clock-note").textContent = `No pude leer /replay/state: ${e.message}`;
		}
		this.loading = false;
		// The clock moved while waiting (a slow answer, a new start): catch up.
		if (this.time !== at) this.draw();
	}

	drawTable() {
		this.fillFloors();
		const body = $id("clock-rooms").querySelector("tbody");
		body.replaceChildren();
		for (const room of this.rooms.filter(r => r.floor === this.floor)) {
			const v = room.readings;
			const row = document.createElement("tr");
			for (const text of [room.label, fixed(v.co2, 0), fixed(v.temperature, 1), fixed(v.humidity, 0), fixed(v.light, 0)]) {
				const cell = document.createElement("td");
				cell.textContent = text;
				row.append(cell);
			}
			const origin = document.createElement("td");
			origin.className = `origin ${room.origin}`;
			origin.textContent = room.origin;
			row.append(origin);
			body.append(row);
		}
		const simulated = this.rooms.some(r => r.origin === "simulado");
		$id("clock-note").textContent = simulated
			? "Los sensores no midieron este momento: los salones con sensor salen simulados."
			: "";
	}

	// One option per floor with spaces. The first time, the floor with the
	// most spaces that have a sensor, so the table opens on measured values.
	fillFloors() {
		const select = $id("clock-floor");
		const floors = [...new Set(this.rooms.map(r => r.floor))].sort((a, b) => a - b);
		if (select.dataset.floors !== floors.join()) {
			select.replaceChildren(...floors.map(f => new Option(f === 0 ? "Planta baja" : `Piso ${f}`, f)));
			select.dataset.floors = floors.join();
		}
		if (this.floor === null && floors.length) {
			const sensors = (f) => this.rooms.filter(r => r.floor === f && r.origin !== "estimado").length;
			this.floor = floors.reduce((best, f) => (sensors(f) > sensors(best) ? f : best));
		}
		select.value = String(this.floor);
	}
}

// "2026-10-05T15:35:00" or "2026-10-05 15:35:00" -> milliseconds, read as UTC.
function parse(text) {
	const iso = text.replace(" ", "T");
	return Date.parse(iso.length === 16 ? `${iso}:00Z` : `${iso}Z`);
}

// Milliseconds -> "2026-10-05T15:35:00", the form the API reads.
function apiTime(ms) {
	return new Date(ms).toISOString().slice(0, 19);
}

// Milliseconds -> "lun 5 oct, 15:35", for the person reading.
function spoken(ms) {
	const d = new Date(ms);
	const hh = String(d.getUTCHours()).padStart(2, "0");
	const mm = String(d.getUTCMinutes()).padStart(2, "0");
	return `${DAYS[d.getUTCDay()]} ${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]}, ${hh}:${mm}`;
}

function fixed(value, digits) {
	return value === null || value === undefined ? "—" : value.toFixed(digits);
}
