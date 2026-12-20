import * as React from "react";
import { Slider as SliderPrimitive } from "radix-ui";
import { cn } from "@/lib/utils";

function Slider({
  className,
  defaultValue,
  value,
  min = 0,
  max = 100,
  ...props
}) {
  const thumbCount = Array.isArray(value)
    ? value.length
    : Array.isArray(defaultValue)
      ? defaultValue.length
      : 1;

  return (
    <SliderPrimitive.Root
      data-slot="slider"
      defaultValue={defaultValue}
      value={value}
      min={min}
      max={max}
      className={cn(
        "relative flex w-full touch-none items-center select-none data-[disabled]:opacity-45",
        className,
      )}
      {...props}
    >
      <SliderPrimitive.Track
        data-slot="slider-track"
        className="relative h-[4px] w-full grow overflow-hidden rounded-full bg-[var(--studio-control)]"
      >
        <SliderPrimitive.Range
          data-slot="slider-range"
          className="absolute h-full bg-[var(--accent)]"
        />
      </SliderPrimitive.Track>
      {Array.from({ length: thumbCount }, (_, idx) => (
        <SliderPrimitive.Thumb
          data-slot="slider-thumb"
          key={idx}
          className={cn(
            "block size-[13px] shrink-0 cursor-pointer rounded-full border-2 border-[var(--accent)] bg-[var(--studio-elevated)] shadow-sm transition-transform",
            "hover:scale-110 focus-visible:scale-110 focus-visible:ring-2 focus-visible:ring-[var(--accent-glow)] focus-visible:outline-none",
            "disabled:pointer-events-none",
          )}
        />
      ))}
    </SliderPrimitive.Root>
  );
}

export { Slider };
