// Narrow local declarations for the React APIs used here. No additional packages.
// Protocol/domain typing is generated separately and remains strict.
declare module 'react' {
  export type ReactNode = JSX.Element | string | number | boolean | null | undefined | ReactNode[];
  export interface RefObject<T> { current: T }
  export type Ref<T> = RefObject<T | null> | ((instance: T | null) => void) | null;
  export type SetStateAction<S> = S | ((previous: S) => S);
  export type Dispatch<A> = (action: A) => void;
  export function useId(): string;
  export function lazy<P>(loader: () => Promise<{ default: (props: P) => JSX.Element }>): (props: P) => JSX.Element;
  export function Suspense(props: { fallback?: ReactNode; children?: ReactNode }): JSX.Element;
  export function useState<S>(initial: S | (() => S)): [S, Dispatch<SetStateAction<S>>];
  export function useRef<T>(initial: T): RefObject<T>;
  export function useEffect(effect: () => void | (() => void), deps?: readonly unknown[]): void;
  export function useMemo<T>(factory: () => T, deps: readonly unknown[]): T;
  export function useCallback<T extends (...args: never[]) => unknown>(callback: T, deps: readonly unknown[]): T;
  export interface CSSProperties { [property: string]: string | number | undefined }
  export interface SyntheticEvent<T = Element> { currentTarget: T; target: EventTarget; preventDefault(): void; stopPropagation(): void }
  export interface PointerEvent<T = Element> extends SyntheticEvent<T> { clientX: number; clientY: number }
  export interface KeyboardEvent<T = Element> extends SyntheticEvent<T> { key: string }
  export interface ChangeEvent<T = Element> extends SyntheticEvent<T> { target: T & EventTarget }
  export interface SVGProps<T> { className?: string; size?: string | number; style?: CSSProperties; ref?: Ref<T>; [key: string]: unknown }
  export interface RefAttributes<T> { ref?: Ref<T> }
  export interface ForwardRefExoticComponent<P> { (props: P): JSX.Element | null }
  export type ComponentType<P = object> = (props: P) => JSX.Element | null;
  export namespace JSX {
    interface Element { readonly type: unknown; readonly props: unknown; readonly key: string | null }
    interface ElementChildrenAttribute { children: unknown }
    interface IntrinsicAttributes { key?: string | number }
    interface Attributes<T = HTMLElement> {
      children?: ReactNode; ref?: Ref<T>; className?: string; style?: CSSProperties;
      onPointerMove?: (event: PointerEvent<T>) => void;
      onPointerLeave?: (event: PointerEvent<T>) => void;
      onBlur?: (event: SyntheticEvent<T>) => void;
      onClose?: (event: SyntheticEvent<T>) => void;
      onClick?: (event: SyntheticEvent<T>) => void;
      onChange?: (event: ChangeEvent<T>) => void;
      onInput?: (event: ChangeEvent<T>) => void;
      onKeyDown?: (event: KeyboardEvent<T>) => void;
      onLoadedMetadata?: (event: SyntheticEvent<T>) => void;
      onTimeUpdate?: (event: SyntheticEvent<T>) => void;
      onSeeked?: (event: SyntheticEvent<T>) => void;
      onPlay?: (event: SyntheticEvent<T>) => void;
      onPause?: (event: SyntheticEvent<T>) => void;
      onEnded?: (event: SyntheticEvent<T>) => void;
      onError?: (event: SyntheticEvent<T>) => void;
      onLoad?: (event: SyntheticEvent<T>) => void;
      [attribute: string]: unknown;
    }
    interface IntrinsicElements {
      a: Attributes<HTMLAnchorElement>; article: Attributes; aside: Attributes; b: Attributes;
      button: Attributes<HTMLButtonElement>; canvas: Attributes<HTMLCanvasElement>;
      code: Attributes; dd: Attributes; details: Attributes<HTMLDetailsElement>; div: Attributes<HTMLDivElement>;
      dialog: Attributes<HTMLDialogElement>; fieldset: Attributes<HTMLFieldSetElement>; legend: Attributes<HTMLLegendElement>; li: Attributes; ul: Attributes;
      svg: Attributes<SVGSVGElement>; defs: Attributes<SVGDefsElement>; marker: Attributes<SVGMarkerElement>; path: Attributes<SVGPathElement>; line: Attributes<SVGLineElement>; g: Attributes<SVGGElement>; rect: Attributes<SVGRectElement>; text: Attributes<SVGTextElement>;
      table: Attributes<HTMLTableElement>; thead: Attributes; tbody: Attributes; tr: Attributes<HTMLTableRowElement>; th: Attributes<HTMLTableCellElement>; td: Attributes<HTMLTableCellElement>; h4: Attributes; textarea: Attributes<HTMLTextAreaElement>;
      dl: Attributes; dt: Attributes; em: Attributes; figcaption: Attributes; figure: Attributes;
      footer: Attributes; h1: Attributes; h2: Attributes; h3: Attributes; header: Attributes;
      hr: Attributes; i: Attributes; img: Attributes<HTMLImageElement>; input: Attributes<HTMLInputElement>;
      label: Attributes<HTMLLabelElement>; main: Attributes; nav: Attributes; ol: Attributes;
      option: Attributes<HTMLOptionElement>; p: Attributes; pre: Attributes; section: Attributes;
      select: Attributes<HTMLSelectElement>; small: Attributes; span: Attributes<HTMLSpanElement>;
      strong: Attributes; summary: Attributes; time: Attributes; video: Attributes<HTMLVideoElement>;
    }
  }
}
declare module 'react/jsx-runtime' {
  export { JSX } from 'react';
  export function jsx(type: unknown, props: unknown, key?: string): import('react').JSX.Element;
  export function jsxs(type: unknown, props: unknown, key?: string): import('react').JSX.Element;
}
declare module 'react-dom/client' {
  export function createRoot(container: Element): { render(node: import('react').ReactNode): void; unmount(): void };
}
