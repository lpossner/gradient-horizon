#!/usr/bin/env ruby
#
# Inline a source file from the repo as a highlighted code block, so a post
# shows the code that lives in femtochat/ instead of a copy that drifts.
#
#   {% include_source femtochat/xxxx-xx-xx-implementation-of-femtochat/model.py python %}
#
# The path is relative to the site root. The language argument is optional and
# defaults to the file extension.

module Jekyll
  class IncludeSourceTag < Liquid::Tag
    SYNTAX = %r{\A(\S+)(?:\s+(\S+))?\z}.freeze

    def initialize(tag_name, markup, tokens)
      super
      @path, @lang = markup.strip.match(SYNTAX).captures
      raise ArgumentError, "include_source: missing file path" if @path.nil?
    end

    def render(context)
      source = File.join(context.registers[:site].source, @path)
      unless File.file?(source)
        raise "include_source: no such file: #{@path}"
      end

      text = File.read(source)
      lang = @lang || File.extname(@path).delete(".")
      fence = "```" * (longest_backtick_run(text) + 1)

      ["#{fence}#{lang}", text.chomp, fence].join("\n")
    end

    private

    # A fence must be longer than any backtick run inside the file, or the
    # block closes early.
    def longest_backtick_run(text)
      text.scan(/`+/).map(&:length).max || 0
    end
  end
end

Liquid::Template.register_tag("include_source", Jekyll::IncludeSourceTag)
