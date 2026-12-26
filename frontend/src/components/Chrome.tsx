import { GithubLogo } from "@phosphor-icons/react";

export const REPO = "https://github.com/VeerbhadraMahant/Discern";

export function Header() {
  return (
    <header className="page flex min-h-14 flex-wrap items-center justify-between gap-x-6 py-1.5">
      <a href="#/" className="panel sign px-4 py-2 text-xl no-underline before:inset-[3px]! before:rounded-[4px]! before:border-[1.5px]! rounded-plate! [--focus:var(--color-blue)]" aria-label="Discern, home">
        Discern
      </a>
      <nav aria-label="Main" className="flex flex-wrap items-center gap-x-5">
        <a href="#checks" className="flex min-h-11 items-center max-sm:hidden">
          What it checks
        </a>
        <a href="#accuracy" className="flex min-h-11 items-center max-sm:hidden">
          Accuracy
        </a>
        <a href={REPO} className="flex min-h-11 items-center gap-1.5">
          <GithubLogo size={20} weight="fill" aria-hidden="true" /> Source code
        </a>
      </nav>
    </header>
  );
}

export function Footer() {
  return (
    <footer className="border-t-4 border-road bg-road text-paint [--focus:var(--color-paint)]">
      <div className="border-t-2 border-paint" />
      <div className="page flex flex-wrap justify-between gap-x-10 gap-y-2 py-8 text-[15px]">
        <p className="max-w-[60ch]">Discern points at moments worth a person's attention. It does not decide fault, issue penalties or identify anyone.</p>
        <p>
          Open source, built on open models. <a href={REPO}>Code and documentation on GitHub</a>
        </p>
      </div>
    </footer>
  );
}
